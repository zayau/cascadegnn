"""Physics-gated, multi-task GNN for cascading-failure severity prediction.

Built on PyTorch Geometric's ``MessagePassing`` base class, with message-passing updates
following the GINE formulation (Hu et al., 2020, "Strategies for Pre-training Graph Neural
Networks").

Components (added step by step):
  1. ``PhysicsGate`` + ``GatedGINEConv``: message passing where each line's messages are scaled
     by a learned "volume knob" computed from its post-outage physics features.
  2. ``LineTripHead``: predicts, for every line, the probability that it trips in the cascade.
  3. ``GridReadout``: summarises the whole grid as one vector (pooled bus summaries + grid-wide
     physics context + a summary of the predicted line trips).
  4. ``BlackoutHead`` + ``blackout_loss``: two-stage (hurdle) prediction of demand not served:
     first "will any demand be lost?", then "how much, if so?".
  5. ``CascadeGNN`` + ``cascade_loss``: the full model wiring 1-4 together, its ablation
     variants (``CASCADE_VARIANTS``) and the combined multi-task training loss.

Shape conventions used throughout:
  n_nodes = buses in the batch, n_edges = directed edges (every line is stored twice, A->B and
  B->A), hidden = width of the bus summaries (embeddings).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool

from .data import EDGE_COLS, GLOBAL_COLS

# Positions of the physics features inside data.edge_attr (see data.EDGE_COLS).
F_POST = EDGE_COLS.index("f_post")
PHYS_EDGE_COLS = [EDGE_COLS.index(c) for c in ("f_post", "d_abs", "log_ratio", "load_post")]


def direction_invariant(edge_attr: torch.Tensor) -> torch.Tensor:
    """Make line features identical for both stored directions of a line.

    Every line appears twice (A->B and B->A). All features are already the same in both
    directions except the signed post-outage flow ``f_post``, whose sign flips with direction.
    Taking its absolute value means the gate and the line-trip head give the *same* answer for
    A->B and B->A, i.e. one value per physical line.
    """
    out = edge_attr.clone()
    out[:, F_POST] = out[:, F_POST].abs()
    return out


class PhysicsGate(nn.Module):
    """Turns each line's physics features into a gate between 0 and 1.

    A small MLP (Linear -> ReLU -> Linear -> sigmoid) reads the post-outage physics features of
    a line and outputs one number per line. The same weights are shared by every line, so it
    learns a general rule ("stressed lines matter") rather than memorising particular lines.

    The weights start from PyTorch's default random initialisation (reproducible via the
    training seed) and are learned jointly with the rest of the model: there is no "correct
    gate" label, so the gate is only shaped by how much it helps the final predictions.

    Args:
        n_phys: number of physics edge features fed to the gate (pass direction-invariant
            features, see ``direction_invariant``, so both directions of a line get one gate).
        hidden: width of the gate's hidden layer.
    """

    def __init__(self, n_phys: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_phys, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, phys: torch.Tensor) -> torch.Tensor:
        """phys: [n_edges, n_phys] -> gate: [n_edges, 1] in (0, 1)."""
        # sigmoid rather than softmax: gates do not compete, so several stressed lines can all be ~1
        return torch.sigmoid(self.net(phys))


class GatedGINEConv(MessagePassing):
    """One round of gated message passing (GINE with a per-line gate).

    For a bus ``i`` with neighbours ``j``:

        message_ji = gate_ji * ReLU(h_j + W_e e_ji)            (what neighbour j sends)
        h_i'       = MLP((1 + eps) * h_i + sum_j message_ji)    (combine with i's own state)

    With every gate equal to 1 this is exactly a GINE layer, which is how the "no gate"
    ablation is run. The layer does not stack itself: the full model applies several of these
    layers in sequence (3 by default), so information travels up to 3 lines away.

    Args:
        hidden: bus embedding width (input width = output width).
        edge_dim: number of edge features.
    """

    def __init__(self, hidden: int, edge_dim: int):
        # aggr="add": messages are summed, not averaged, so a bus can tell one stressed incoming
        # line apart from several (the key property of GIN, Xu et al., 2019).
        super().__init__(aggr="add")
        self.edge_lin = nn.Linear(edge_dim, hidden)      # line features -> same width as bus summaries
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.eps = nn.Parameter(torch.zeros(1))          # learned weight on the bus's own state

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                gate: torch.Tensor) -> torch.Tensor:
        """h: [n_nodes, hidden], edge_attr: [n_edges, edge_dim], gate: [n_edges, 1] -> [n_nodes, hidden]."""
        # propagate() calls message() once per directed edge and sums the results at the target bus
        agg = self.propagate(edge_index, h=h, e=self.edge_lin(edge_attr), gate=gate)
        return self.mlp((1 + self.eps) * h + agg)

    def message(self, h_j: torch.Tensor, e: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Message along each edge j -> i. PyG fills ``h_j`` with the summary of the source bus j."""
        return gate * torch.relu(h_j + e)


class LineTripHead(nn.Module):
    """Predicts, for every line, the probability that it trips during the cascade.

    A line's prediction uses the final summaries of its two end buses plus the line's own
    features. The two summaries are combined symmetrically (sum and absolute difference), so
    A->B and B->A get the same prediction:

        z_ij  = [h_i + h_j,  |h_i - h_j|,  W_e e_ij]
        logit = MLP(z_ij),   P(line trips) = sigmoid(logit)

    It returns logits (not probabilities) because the training loss
    (``BCEWithLogitsLoss``) applies the sigmoid itself in a numerically stable way.

    Args:
        hidden: bus embedding width.
        edge_dim: number of edge features (pass direction-invariant features).
    """

    def __init__(self, hidden: int, edge_dim: int):
        super().__init__()
        self.edge_lin = nn.Linear(edge_dim, hidden)
        self.mlp = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """h: [n_nodes, hidden], edge_attr: [n_edges, edge_dim] -> trip logits: [n_edges]."""
        h_src, h_dst = h[edge_index[0]], h[edge_index[1]]
        z = torch.cat([h_src + h_dst, (h_src - h_dst).abs(), self.edge_lin(edge_attr)], dim=1)
        return self.mlp(z).squeeze(-1)


class GridReadout(nn.Module):
    """Summarises the whole grid (one graph) as a single vector for the blackout prediction.

    The vector is the concatenation of up to four parts:

        [ sum of bus summaries,       how much is going on across the whole grid
          max of bus summaries,       the single worst spot in the grid
          context(u),                 grid-wide physics numbers (data.GLOBAL_COLS): fraction of
                                      lines out, fraction of buses islanded, worst post-outage
                                      loading, fraction of overloaded lines, rerouted flow
          trip summary ]              mean and max predicted trip probability over the lines

    Sum pooling is used because demand lost is a total over the grid; max pooling keeps the
    local hot spot that a sum could dilute. The trip summary links the two tasks: the blackout
    prediction can use "how many lines are likely to fail". Gradients flow through it, so the
    blackout loss also trains the line-trip head.

    Args:
        hidden: bus embedding width.
        use_context: include the grid-wide physics context (switched off in an ablation).
        use_trip_summary: include the predicted-trip summary (switched off in an ablation).
        pooling: "summax" (sum and max of bus summaries) or "max" (max only, as in the baselines).
    """

    def __init__(self, hidden: int, use_context: bool = True, use_trip_summary: bool = True,
                 pooling: str = "summax"):
        super().__init__()
        assert pooling in ("summax", "max")
        self.pooling = pooling
        self.ctx = nn.Sequential(nn.Linear(len(GLOBAL_COLS), hidden), nn.ReLU()) if use_context else None
        self.use_trip_summary = use_trip_summary
        n_pool = 2 if pooling == "summax" else 1
        self.out_dim = n_pool * hidden + (hidden if use_context else 0) + (2 if use_trip_summary else 0)

    def forward(self, h: torch.Tensor, batch: torch.Tensor, u: torch.Tensor,
                trip_logits: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """h: [n_nodes, hidden], batch: graph id of every bus, u: [n_graphs, len(GLOBAL_COLS)],
        trip_logits: [n_edges] -> graph vectors: [n_graphs, out_dim]."""
        n_graphs = u.size(0)
        parts = [global_max_pool(h, batch, size=n_graphs)]
        if self.pooling == "summax":
            parts.insert(0, global_add_pool(h, batch, size=n_graphs))
        if self.ctx is not None:
            parts.append(self.ctx(u))
        if self.use_trip_summary:
            p = torch.sigmoid(trip_logits).unsqueeze(1)          # [n_edges, 1] trip probabilities
            edge_graph = batch[edge_index[0]]                     # graph id of every edge
            parts += [global_mean_pool(p, edge_graph, size=n_graphs),
                      global_max_pool(p, edge_graph, size=n_graphs)]
        return torch.cat(parts, dim=1)


class BlackoutHead(nn.Module):
    """Two-stage ("hurdle") prediction of demand not served (DNS) from the grid vector.

    About 80% of scenarios lose no demand at all, while a few lose a lot. A single regression
    output struggles to sit exactly at zero most of the time *and* reach the rare large values,
    so the prediction is split into two questions, each answered by a small MLP:

        stage 1:  P(any demand lost) = sigmoid(MLP_1(g))
        stage 2:  amount if lost     = softplus(MLP_2(g))        (softplus keeps it >= 0)
        prediction                   = P(any demand lost) * amount

    The product is the expected demand lost, which is the value that minimises squared error
    (the quantity behind R^2). With ``two_stage=False`` the head is a single MLP trained directly
    on DNS, like the baselines; that is the "single-stage" ablation.

    This is the hurdle model from econometrics (Cragg, 1971; Mullahy, 1986) applied to a GNN.

    Args:
        in_dim: width of the grid vector (``GridReadout.out_dim``).
        hidden: hidden width of each MLP.
        two_stage: use the two-stage head (True) or a single regression output (False).
    """

    def __init__(self, in_dim: int, hidden: int, two_stage: bool = True):
        super().__init__()
        # builds a fresh, independent MLP (in_dim -> hidden -> 1) each time it is called
        mlp = lambda: nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.two_stage = two_stage
        self.amount_net = mlp()                           # stage 2 (or the single output)
        self.lost_net = mlp() if two_stage else None      # stage 1: was any demand lost?

    def forward(self, g: torch.Tensor) -> dict[str, torch.Tensor]:
        """g: [n_graphs, in_dim] -> dict with ``pred`` [n_graphs] (and the two stages if used).

        The stages are returned separately because ``blackout_loss`` trains each on its own
        question; evaluation only uses ``pred``. ``squeeze(-1)`` turns [n_graphs, 1] into [n_graphs].
        """
        if not self.two_stage:
            return {"pred": self.amount_net(g).squeeze(-1)}
        lost_logit = self.lost_net(g).squeeze(-1)                 # raw score; sigmoid gives P(lost)
        amount = F.softplus(self.amount_net(g)).squeeze(-1)       # smooth, always > 0
        return {"lost_logit": lost_logit, "amount": amount, "pred": torch.sigmoid(lost_logit) * amount}


def blackout_loss(out: dict[str, torch.Tensor], y: torch.Tensor, ev_weight: float = 0.0) -> torch.Tensor:
    """Training loss for ``BlackoutHead``.

    Two-stage: binary cross-entropy for "any demand lost?" on every graph, plus squared error
    of the amount on the graphs that really lost demand (stage 2 is only asked "how much"
    when the answer is non-zero). Single-stage: plain squared error, as for the baselines.

    Expected-value term (``ev_weight`` > 0, two-stage only): squared error of the *final*
    prediction P(lost) x amount on every graph. Without it, nothing penalises a confident
    stage 1 multiplied by a large stage-2 amount when no demand was lost; on unseen outages
    that look dangerous but are absorbed by the grid, this produced confident false alarms
    (IEEE-24 folds 2 and 3). The term makes the two stages answer jointly for the number
    that R^2 actually scores.

    Args:
        out: output of ``BlackoutHead.forward``.
        y: [n_graphs] true DNS, in the same (scaled) units as the predictions.
        ev_weight: weight of the expected-value term (0 = original two-stage loss).
    """
    if "lost_logit" not in out:                          # single-stage ablation
        return F.mse_loss(out["pred"], y)
    lost = y > 0                                         # True for graphs that lost demand
    loss = F.binary_cross_entropy_with_logits(out["lost_logit"], lost.float())
    if lost.any():                                       # a batch can contain no blackout at all
        loss = loss + F.mse_loss(out["amount"][lost], y[lost])   # stage 2 only on real blackouts
    if ev_weight > 0:                                    # final prediction, on every graph
        loss = loss + ev_weight * F.mse_loss(out["pred"], y)
    return loss


# Ablation variants of the full model: name -> switches passed to CascadeGNN.
# Each variant removes exactly one component; "cascade" is the full design.
CASCADE_VARIANTS = {
    "cascade": {},
    "cascade-nogate": {"use_gate": False},        # plain GINE messages (all gates = 1)
    "cascade-notrip": {"use_trip_head": False},   # no line-trip task, no trip summary in the readout
    "cascade-nocontext": {"use_context": False},  # no grid-wide physics context in the readout
    "cascade-onestage": {"two_stage": False},     # single regression output instead of the hurdle head
}

# Diagnostic build-up from a GINE-like core (everything off, single-stage head), adding one
# component at a time. "core-max" should match the GINE baseline; any gap would reveal an
# implementation difference rather than a design effect.
_CORE = {"use_gate": False, "use_trip_head": False, "use_context": False, "two_stage": False}
CASCADE_VARIANTS.update({
    "core-max": {**_CORE, "pooling": "max"},
    "core": dict(_CORE),                                   # + sum pooling
    "core+gate": {**_CORE, "use_gate": True},
    "core+context": {**_CORE, "use_context": True},
    "core+trip": {**_CORE, "use_trip_head": True},
})

# Revised design (v2), chosen from the diagnostics above: max pooling (sum pooling failed badly on
# unseen outages), the line-trip head (the component that helped) and a single-stage output head
# (the two-stage head made training unstable). The gate and the grid context are tested on top.
_V2 = {"use_gate": False, "use_trip_head": True, "use_context": False, "two_stage": False, "pooling": "max"}
CASCADE_VARIANTS.update({
    "v2": dict(_V2),
    "v2+gate": {**_V2, "use_gate": True},
    "v2+context": {**_V2, "use_context": True},
    "v2+gate+context": {**_V2, "use_gate": True, "use_context": True},
})

# FINAL MODEL: "v2+context" (best on IEEE-24 unseen outages, 3 seeds x 5 folds).
# Its ablations: minus context = "v2", plus gate = "v2+gate+context", minus line-trip task =
# "v2+context-notrip" (below), minus physics features = "v2+context" run with --features base.
FINAL_MODEL = "v2+context"
CASCADE_VARIANTS["v2+context-notrip"] = {**_V2, "use_context": True, "use_trip_head": False}


class CascadeGNN(nn.Module):
    """The full model: physics gate -> gated message passing -> line-trip head -> grid readout
    -> two-stage blackout head.

    Forward pass for a batch of grids:
      1. compute one gate per line from direction-invariant physics features (PhysicsGate);
      2. embed the bus features and run ``layers`` rounds of GatedGINEConv (ReLU after each,
         no residual connections, mirroring the GINE baseline so ablations isolate our changes);
      3. predict a trip logit for every line (LineTripHead);
      4. summarise every grid as one vector (GridReadout);
      5. predict demand lost (BlackoutHead).

    Two versions of the line features are used on purpose:
      * signed (``ea_dir``) for messages: for an edge j -> i, ``f_post`` > 0 means power flows
        from j into i after the outage, which is useful for bus i (the GINE baseline gets it too);
      * direction-invariant (``ea_sym``) for the gate and the line-trip head, which must give one
        value per physical line, identical for A->B and B->A.

    If the chosen feature set lacks the physics edge features (e.g. "base"), the gate and the
    grid-wide context are switched off automatically, because both are computed from physics.

    Args:
        node_cols, edge_cols: columns of ``data.x`` / ``data.edge_attr`` to use (see data.FEATURE_SETS).
        hidden: width of the bus summaries.
        layers: rounds of message passing.
        use_gate, use_trip_head, use_context, two_stage: component switches for the ablations.
    """

    def __init__(self, node_cols: list[int], edge_cols: list[int], hidden: int = 32, layers: int = 3,
                 use_gate: bool = True, use_trip_head: bool = True, use_context: bool = True,
                 two_stage: bool = True, pooling: str = "summax"):
        super().__init__()
        # The gate and the grid-wide context (data.u) are derived from the DC power flow,
        # so they are only used when the physics edge features are part of the input.
        has_phys = all(c in edge_cols for c in PHYS_EDGE_COLS)
        # Column selections live in buffers so they move to the GPU together with the model.
        self.register_buffer("node_cols", torch.tensor(node_cols, dtype=torch.long))
        self.register_buffer("edge_cols", torch.tensor(edge_cols, dtype=torch.long))
        self.node_in = nn.Linear(len(node_cols), hidden)                  # bus features -> summaries
        self.gate = PhysicsGate(len(PHYS_EDGE_COLS)) if (use_gate and has_phys) else None
        self.layers = nn.ModuleList([GatedGINEConv(hidden, len(edge_cols)) for _ in range(layers)])
        self.trip_head = LineTripHead(hidden, len(edge_cols)) if use_trip_head else None
        # Without the trip head there is nothing to summarise, so the trip summary goes too.
        self.readout = GridReadout(hidden, use_context=use_context and has_phys, use_trip_summary=use_trip_head,
                                   pooling=pooling)
        self.blackout = BlackoutHead(self.readout.out_dim, hidden, two_stage)

    def forward(self, data) -> dict[str, torch.Tensor]:
        """Returns the BlackoutHead outputs (``pred`` etc., one per grid) plus ``trip_logit``
        (one per directed edge, or None) and ``gate`` (one per directed edge)."""
        ea_dir = data.edge_attr[:, self.edge_cols]                 # signed, for messages
        ea_sym_full = direction_invariant(data.edge_attr)           # same for A->B and B->A
        ea_sym = ea_sym_full[:, self.edge_cols]                     # for the line-trip head

        # 1. one volume knob per line ("no gate" ablation: every line at full volume)
        if self.gate is not None:
            gate = self.gate(ea_sym_full[:, PHYS_EDGE_COLS])
        else:
            gate = ea_dir.new_ones(ea_dir.size(0), 1)

        # 2. bus summaries, then `layers` rounds of gated message passing
        h = self.node_in(data.x[:, self.node_cols])
        for layer in self.layers:
            h = torch.relu(layer(h, data.edge_index, ea_dir, gate))

        # 3-5. which lines trip, one vector per grid, demand lost
        trip_logit = self.trip_head(h, data.edge_index, ea_sym) if self.trip_head is not None else None
        g = self.readout(h, data.batch, data.u, trip_logit, data.edge_index)
        out = self.blackout(g)
        out.update(trip_logit=trip_logit, gate=gate.squeeze(-1))  # kept for the loss and for analysis
        return out


def cascade_loss(out: dict[str, torch.Tensor], y: torch.Tensor, trip_label: torch.Tensor,
                 trip_weight: float = 1.0, trip_pos_weight: torch.Tensor | None = None,
                 ev_weight: float = 0.0) -> torch.Tensor:
    """Multi-task training loss: blackout loss + ``trip_weight`` x line-trip loss.

    The line-trip loss is binary cross-entropy over all directed edges. Only about 0.5% of
    lines trip, so ``trip_pos_weight`` (> 1) makes a missed trip cost more than a false alarm;
    without it the head could score well by predicting "never trips".

    Args:
        out: output of ``CascadeGNN.forward``.
        y: [n_graphs] scaled DNS targets.
        trip_label: [n_edges] 1 if the line tripped in the cascade (``data.edge_mask``).
        trip_weight: weight of the line-trip task (0 disables it).
        trip_pos_weight: weight of the positive (tripped) class in the trip loss.
        ev_weight: weight of the expected-value term in the blackout loss (see ``blackout_loss``).
    """
    loss = blackout_loss(out, y, ev_weight)
    if out.get("trip_logit") is not None and trip_weight > 0:
        loss = loss + trip_weight * F.binary_cross_entropy_with_logits(
            out["trip_logit"], trip_label, pos_weight=trip_pos_weight)
    return loss
