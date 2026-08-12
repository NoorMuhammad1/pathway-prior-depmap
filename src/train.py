"""Training and evaluation harness for the preregistered comparison.

Both models get the same optimiser, budget, batching, and features. Only the
architecture differs, and the flat baseline's width is chosen so its
parameter count matches the graph model. Standardisation is fit on training
cell lines only, so no information from the held-out lineage leaks into the
features.

The primary outcome is Spearman correlation between predicted and observed
gene effect over all observed entries of the held-out lineage, one value per
seed. The paired per-seed primary outcomes of the two models feed a Wilcoxon
signed-rank test. Secondary outcomes are mean squared error and the same two
metrics split into isolated nodes (no pathway partners) and connected nodes,
which is where a topology effect should show up or fail to.
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, wilcoxon

from models import (RGCNDependencyModel, FlatBaseline, match_baseline_width,
                    count_parameters)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def standardize(X, train_cells):
    """Per-node z-score fit on training cell lines. X is [cells, nodes, 1]."""
    x = X[:, :, 0]
    mu = np.nanmean(x[train_cells], axis=0)
    sd = np.nanstd(x[train_cells], axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    z = (x - mu) / sd
    z = np.nan_to_num(z, nan=0.0)
    return z[:, :, None].astype(np.float32)


def masked_mse(pred, target, mask):
    diff = (pred - target)[mask]
    return (diff * diff).mean()


def _metrics(pred, obs, mask):
    """Spearman and MSE over the masked entries. pred/obs/mask are [nodes, B]."""
    p = pred[mask]
    o = obs[mask]
    if p.size < 3 or np.std(p) == 0 or np.std(o) == 0:
        return float('nan'), float('nan')
    rho = spearmanr(p, o).correlation
    mse = float(np.mean((p - o) ** 2))
    return float(rho), mse


def evaluate(model, X_std, Y, adjacencies, test_cells, node_degree):
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X_std[test_cells]).permute(1, 0, 2).contiguous()
        pred = model(xb, adjacencies).cpu().numpy()      # [nodes, B]
    obs = Y[test_cells].T                                # [nodes, B]
    mask = np.isfinite(obs)

    isolated = node_degree == 0
    connected = node_degree > 0

    rho_all, mse_all = _metrics(pred, obs, mask)
    rho_iso, mse_iso = _metrics(pred, obs, mask & isolated[:, None])
    rho_con, mse_con = _metrics(pred, obs, mask & connected[:, None])
    return {
        'spearman_all': rho_all, 'mse_all': mse_all,
        'spearman_isolated': rho_iso, 'mse_isolated': mse_iso,
        'spearman_connected': rho_con, 'mse_connected': mse_con,
        'n_isolated': int(isolated.sum()), 'n_connected': int(connected.sum()),
    }


def train_one(model, X_std, Y, adjacencies, train_cells, seed,
              epochs=150, lr=5e-3, batch_cells=32, weight_decay=1e-5):
    set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_idx = np.where(train_cells)[0]

    Yt = torch.from_numpy(Y)
    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(train_idx)
        for start in range(0, len(perm), batch_cells):
            batch = perm[start:start + batch_cells]
            xb = torch.from_numpy(X_std[batch]).permute(1, 0, 2).contiguous()
            yb = Yt[batch].T                              # [nodes, B]
            mask = torch.isfinite(yb)
            if not mask.any():
                continue
            opt.zero_grad()
            pred = model(xb, adjacencies)
            loss = masked_mse(pred, torch.nan_to_num(yb), mask)
            loss.backward()
            opt.step()
    return model


def build_models(in_dim, num_relations, hidden=32, emb=32, num_bases=2,
                 rgcn_layers=1, flat_layers=2, dropout=0.1):
    rgcn = RGCNDependencyModel(in_dim, hidden, emb, num_relations, num_bases,
                               num_layers=rgcn_layers, dropout=dropout)
    target = count_parameters(rgcn)
    width, flat_params = match_baseline_width(target, in_dim,
                                              num_layers=flat_layers,
                                              dropout=dropout)
    flat = FlatBaseline(in_dim, width, num_layers=flat_layers, dropout=dropout)
    return rgcn, flat, {'rgcn_params': target, 'flat_params': flat_params,
                        'flat_width': width, 'rgcn_layers': rgcn_layers,
                        'flat_layers': flat_layers}


def run_protocol(data, adjacencies, node_degree, held_out_lineage,
                 seeds=range(10), epochs=150, lr=5e-3, batch_cells=32,
                 rgcn_layers=1, flat_layers=2, verbose=True,
                 checkpoint_path=None):
    import json
    import time as _time
    from dataset import lineage_ood_split
    train_cells, test_cells = lineage_ood_split(data['lineage'], held_out_lineage)
    X_std = standardize(data['X'], train_cells)
    Y = data['Y']
    in_dim = X_std.shape[2]
    num_relations = len(adjacencies)

    rows = []
    for seed in seeds:
        t_seed = _time.time()
        set_seed(seed)
        rgcn, flat, sizes = build_models(in_dim, num_relations,
                                         rgcn_layers=rgcn_layers,
                                         flat_layers=flat_layers)
        rgcn = train_one(rgcn, X_std, Y, adjacencies, train_cells, seed,
                         epochs=epochs, lr=lr, batch_cells=batch_cells)
        flat = train_one(flat, X_std, Y, adjacencies, train_cells, seed,
                         epochs=epochs, lr=lr, batch_cells=batch_cells)
        r_eval = evaluate(rgcn, X_std, Y, adjacencies, test_cells, node_degree)
        f_eval = evaluate(flat, X_std, Y, adjacencies, test_cells, node_degree)
        row = {'seed': seed, 'rgcn': r_eval, 'flat': f_eval, 'sizes': sizes,
               'seed_sec': round(_time.time() - t_seed, 1)}
        rows.append(row)
        if checkpoint_path:
            with open(checkpoint_path, 'a', encoding='utf-8') as ck:
                ck.write(json.dumps(row, default=str) + '\n')
        if verbose:
            print(f"seed {seed}: rgcn rho={r_eval['spearman_all']:.4f} "
                  f"flat rho={f_eval['spearman_all']:.4f} "
                  f"(rgcn {sizes['rgcn_params']}p / flat {sizes['flat_params']}p) "
                  f"[{row['seed_sec']}s]", flush=True)

    rgcn_primary = np.array([r['rgcn']['spearman_all'] for r in rows])
    flat_primary = np.array([r['flat']['spearman_all'] for r in rows])
    stat, pval = wilcoxon(rgcn_primary, flat_primary) if len(rows) >= 1 and \
        np.any(rgcn_primary != flat_primary) else (float('nan'), float('nan'))

    summary = {
        'held_out_lineage': held_out_lineage,
        'n_test_cells': int(np.sum(lineage_ood_split(data['lineage'],
                                                     held_out_lineage)[1])),
        'seeds': list(seeds),
        'rgcn_spearman_mean': float(np.nanmean(rgcn_primary)),
        'rgcn_spearman_std': float(np.nanstd(rgcn_primary)),
        'flat_spearman_mean': float(np.nanmean(flat_primary)),
        'flat_spearman_std': float(np.nanstd(flat_primary)),
        'wilcoxon_stat': float(stat),
        'wilcoxon_p': float(pval),
        'rows': rows,
    }
    return summary
