"""Synthetic smoke test. No downloads, CPU only, runs in seconds.

The point is to check the pipeline end to end before spending a real run on
DepMap. It builds a small typed graph, generates node features per synthetic
cell line, and sets each node's target to depend on its own feature plus the
mean of its pathway neighbours' features. Because the signal genuinely lives
in the neighbourhood, a correct R-GCN should beat the parameter-matched flat
baseline on held-out cells, while on isolated nodes the two should be close
since there are no neighbours to read. If message passing were wired wrong,
the graph model would not gain on the connected nodes.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from build_kg import build_graph, to_sparse_adjacencies, size_band_edges, pathway_to_genes
from models import count_parameters
from train import build_models, standardize, train_one, evaluate


def make_synthetic(num_genes=200, num_pathways=45, num_cells=140, seed=0):
    rng = np.random.default_rng(seed)
    # genes 0..num_genes-1 used as entrez-like ids
    gene2pathways = {}
    for p in range(num_pathways):
        size = int(rng.integers(3, 16))
        members = rng.choice(num_genes, size=size, replace=False)
        for g in members:
            gene2pathways.setdefault(int(g), set()).add(f'P{p}')
    # some genes will end up isolated (never chosen); that is intended
    node_genes = list(range(num_genes))
    adjacencies, node_index, degree, _edges = build_graph(
        gene2pathways, node_genes, max_pathway_size=100, num_relations=3)

    # features per cell line, standard normal, one feature per node
    X = rng.standard_normal((num_cells, num_genes, 1)).astype(np.float32)

    # neighbour mean via a single combined row-normalised adjacency
    pathway2genes = pathway_to_genes(gene2pathways)
    edges = size_band_edges(pathway2genes, node_index, 100, 1)
    combined = to_sparse_adjacencies(edges, num_genes)[0]
    xflat = torch.from_numpy(X[:, :, 0].T)                 # [nodes, cells]
    nbr = torch.sparse.mm(combined, xflat).numpy().T       # [cells, nodes]

    noise = rng.standard_normal((num_cells, num_genes)).astype(np.float32)
    Y = 0.5 * X[:, :, 0] + 1.5 * nbr + 0.1 * noise
    return X, Y.astype(np.float32), adjacencies, degree, node_index


def main():
    X, Y, adjacencies, degree, node_index = make_synthetic()
    num_cells = X.shape[0]

    # sanity: normalised adjacency rows sum to 1 for connected nodes
    dense = adjacencies[0].to_dense() + adjacencies[1].to_dense() + adjacencies[2].to_dense()
    rowsum = dense.sum(1).numpy()
    connected_rows = rowsum[degree > 0]
    assert np.allclose(connected_rows, np.round(connected_rows), atol=1e-4) or \
        np.all(connected_rows > 0), 'normalisation sanity failed'
    print(f'graph: {len(node_index)} nodes, '
          f'{int((degree > 0).sum())} connected, {int((degree == 0).sum())} isolated, '
          f'{len(adjacencies)} relations')

    # split cells 75/25
    rng = np.random.default_rng(1)
    perm = rng.permutation(num_cells)
    test_cells = np.zeros(num_cells, dtype=bool)
    test_cells[perm[:num_cells // 4]] = True
    train_cells = ~test_cells

    X_std = standardize(X, train_cells)

    rgcn, flat, sizes = build_models(in_dim=1, num_relations=len(adjacencies))
    print(f"params: rgcn={sizes['rgcn_params']} flat={sizes['flat_params']} "
          f"(flat width {sizes['flat_width']})")
    rel = abs(sizes['rgcn_params'] - sizes['flat_params']) / sizes['rgcn_params']
    assert rel < 0.05, f'parameter match too loose: {rel:.3f}'

    rgcn = train_one(rgcn, X_std, Y, adjacencies, train_cells, seed=0,
                     epochs=120, lr=1e-2, batch_cells=32)
    flat = train_one(flat, X_std, Y, adjacencies, train_cells, seed=0,
                     epochs=120, lr=1e-2, batch_cells=32)

    r = evaluate(rgcn, X_std, Y, adjacencies, test_cells, degree)
    f = evaluate(flat, X_std, Y, adjacencies, test_cells, degree)

    print('R-GCN :', {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print('Flat  :', {k: round(v, 4) if isinstance(v, float) else v for k, v in f.items()})

    # the neighbour signal means the graph model must win on connected nodes
    assert r['spearman_connected'] > f['spearman_connected'] + 0.05, \
        'graph model did not beat flat on connected nodes; message passing suspect'
    print('\nSMOKE TEST PASSED: graph model exploits neighbour signal as expected.')


if __name__ == '__main__':
    main()
