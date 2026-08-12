"""Models for the pathway-prior dependency pilot.

Two predictors share an interface. The graph model is a relational graph
convolution with basis decomposition (Schlichtkrull et al. 2018, ESWC). The
control is a flat multilayer perceptron on the same node features with no
message passing. A helper picks the control's width so its trainable
parameter count matches the graph model, which is what makes a graph win
attributable to topology rather than to raw capacity.

Message passing is vectorised across a batch of cell lines. Node features
arrive as [N, B, in_dim] where N is the number of gene nodes and B is the
number of cell lines in the batch. The same relation adjacencies apply to
every cell line, so the batch folds into the feature dimension before the
sparse multiply and unfolds afterwards. One sparse product does the work for
the whole batch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class RGCNLayer(nn.Module):
    """One relational graph-convolution layer with basis decomposition.

    The weight for relation r is W_r = sum_b coeff[r, b] * basis[b], so the
    parameter count scales with the number of bases, not the number of
    relations. A separate self-connection weight carries a node's own state.
    """

    def __init__(self, in_dim, out_dim, num_relations, num_bases):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_relations = num_relations
        self.num_bases = num_bases

        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.coeff = nn.Parameter(torch.empty(num_relations, num_bases))
        self.self_weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_uniform_(self.bases, gain=gain)
        nn.init.xavier_uniform_(self.coeff)
        nn.init.xavier_uniform_(self.self_weight, gain=gain)
        nn.init.zeros_(self.bias)

    def relation_weights(self):
        # [R, in, out] from [R, num_bases] x [num_bases, in, out]
        return torch.einsum('rb,bio->rio', self.coeff, self.bases)

    def forward(self, x, adjacencies):
        # x: [N, B, in_dim]; adjacencies: list of R sparse [N, N], normalised
        n, b, _ = x.shape
        x_flat = x.reshape(n, b * self.in_dim).contiguous()

        w_r = self.relation_weights()  # [R, in, out]
        out = torch.einsum('nbi,io->nbo', x, self.self_weight)
        for r, adj in enumerate(adjacencies):
            agg = torch.sparse.mm(adj, x_flat)        # [N, B*in]
            agg = agg.reshape(n, b, self.in_dim)       # [N, B, in]
            out = out + torch.einsum('nbi,io->nbo', agg, w_r[r])
        return out + self.bias


class RGCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_relations, num_bases,
                 num_layers=2, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            RGCNLayer(dims[i], dims[i + 1], num_relations, num_bases)
            for i in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adjacencies):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, adjacencies)
            if i < len(self.layers) - 1:
                h = self.dropout(F.relu(h))
        return h


class DependencyHead(nn.Module):
    """Maps a per-node embedding to a scalar gene-effect prediction."""

    def __init__(self, in_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h):
        return self.net(h).squeeze(-1)  # [N, B]


class RGCNDependencyModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, emb_dim, num_relations, num_bases,
                 num_layers=2, head_hidden=None, dropout=0.1):
        super().__init__()
        self.encoder = RGCNEncoder(in_dim, hidden_dim, emb_dim, num_relations,
                                   num_bases, num_layers, dropout)
        self.head = DependencyHead(emb_dim, head_hidden)

    def forward(self, x, adjacencies):
        return self.head(self.encoder(x, adjacencies))


class FlatBaseline(nn.Module):
    """Per-node MLP with no message passing. Accepts adjacencies and ignores
    them so the training loop can treat both models the same way."""

    def __init__(self, in_dim, hidden_dim, num_layers=2, dropout=0.1):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden_dim
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, adjacencies=None):
        return self.net(x).squeeze(-1)  # [N, B]


def match_baseline_width(target_params, in_dim, num_layers=2, dropout=0.1,
                         max_width=8192):
    """Binary-search the flat baseline hidden width whose parameter count is
    closest to target_params. Returns (width, param_count)."""
    lo, hi = 1, max_width
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        n = count_parameters(FlatBaseline(in_dim, mid, num_layers, dropout))
        if best is None or abs(n - target_params) < abs(best[1] - target_params):
            best = (mid, n)
        if n < target_params:
            lo = mid + 1
        else:
            hi = mid - 1
    return best
