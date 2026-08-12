"""Run the preregistered pilot on real DepMap data.

Wires the pieces together. Load the protein-coding set and the Reactome
mapping already cached by the coverage step, load the DepMap 24Q4 Public
tables, build the typed co-membership graph over the shared gene set, hold
out one large lineage, and run the R-GCN against the parameter-matched flat
baseline across seeds under the fixed protocol. Raw per-seed numbers and a
summary are written to results/.

Usage:
  python run_experiment.py --seeds 10 --epochs 150 --cap 100 --relations 3
  python run_experiment.py --seeds 1 --epochs 20            # quick calibration
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from build_kg import load_reactome_gene_pathway, build_graph, to_sparse_adjacencies
from dataset import load_depmap, largest_lineages
from train import run_protocol

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
CACHE = os.path.join(DATA, 'cache')
RESULTS = os.path.join(ROOT, 'results')

RELEASE = 'DepMap 24Q4 Public'
CRISPR = os.path.join(DATA, 'depmap', 'CRISPRGeneEffect.csv')
EXPR = os.path.join(DATA, 'depmap', 'OmicsExpressionProteinCodingGenesTPMLogp1.csv')
MODEL = os.path.join(DATA, 'depmap', 'Model.csv')
REACTOME = os.path.join(DATA, 'NCBI2Reactome_All_Levels.txt')
HGNC = os.path.join(DATA, 'gene_with_protein_product.txt')


def load_protein_coding(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        header = fh.readline().rstrip('\n').split('\t')
        col = header.index('entrez_id')
        out = set()
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) > col and parts[col].strip():
                try:
                    out.add(int(float(parts[col])))
                except ValueError:
                    pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--cap', type=int, default=100)
    ap.add_argument('--relations', type=int, default=3)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=5e-3)
    ap.add_argument('--held-out', type=str, default=None,
                    help='OncotreeLineage to hold out; default picks a large one')
    ap.add_argument('--layers', type=int, default=1, help='R-GCN encoder depth')
    ap.add_argument('--tag', type=str, default='main')
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    import torch
    torch.set_num_threads(os.cpu_count() or 6)
    print(f'torch threads: {torch.get_num_threads()}', flush=True)
    t0 = time.time()

    cache_path = os.path.join(CACHE, f'bundle_cap{args.cap}_rel{args.relations}.npz')
    if os.path.exists(cache_path):
        print(f'loading cached bundle {os.path.basename(cache_path)} ...', flush=True)
        z = np.load(cache_path, allow_pickle=True)
        data = {'node_genes': z['node_genes'], 'cell_lines': z['cell_lines'],
                'X': z['X'], 'Y': z['Y'], 'lineage': z['lineage']}
        degree = z['degree']
        n_nodes = len(data['node_genes'])
        edges = []
        for r in range(int(z['num_relations'])):
            edges.append((z[f'edge{r}_row'], z[f'edge{r}_col']))
        adjacencies = to_sparse_adjacencies(edges, n_nodes)
    else:
        print('loading protein-coding set and Reactome mapping ...', flush=True)
        coding = load_protein_coding(HGNC)
        gene2pathways = load_reactome_gene_pathway(REACTOME)

        print('loading DepMap tables (this reads ~1 GB of csv) ...', flush=True)
        data = load_depmap(CRISPR, EXPR, MODEL, coding)
        n_nodes = len(data['node_genes'])
        print(f'  nodes {n_nodes}  cell lines {len(data["cell_lines"])}', flush=True)

        print('building pathway graph ...', flush=True)
        adjacencies, node_index, degree, edges = build_graph(
            gene2pathways, data['node_genes'],
            max_pathway_size=args.cap, num_relations=args.relations)

        print(f'caching bundle to {os.path.basename(cache_path)} ...', flush=True)
        save_kw = {'node_genes': np.array(data['node_genes']),
                   'cell_lines': np.array(data['cell_lines']),
                   'X': data['X'], 'Y': data['Y'],
                   'lineage': data['lineage'].astype(str),
                   'degree': degree, 'num_relations': args.relations}
        for r, (row, col) in enumerate(edges):
            save_kw[f'edge{r}_row'] = row
            save_kw[f'edge{r}_col'] = col
        np.savez_compressed(cache_path, **save_kw)

    n_cells = len(data['cell_lines'])
    n_edges = [int(a._nnz()) if hasattr(a, '_nnz') else None for a in adjacencies]
    n_connected = int((degree > 0).sum())
    print(f'  connected {n_connected}  isolated {n_nodes - n_connected}  '
          f'edges/relation {n_edges}', flush=True)

    lineages = largest_lineages(data['lineage'], k=8)
    print('  largest lineages:', lineages, flush=True)
    held_out = args.held_out or lineages[0][0]
    print(f'  held-out lineage: {held_out}', flush=True)

    ckpt = os.path.join(RESULTS, f'checkpoint_{args.tag}.jsonl')
    if os.path.exists(ckpt):
        os.remove(ckpt)
    summary = run_protocol(
        data, adjacencies, degree, held_out,
        seeds=range(args.seeds), epochs=args.epochs,
        lr=args.lr, batch_cells=args.batch, rgcn_layers=args.layers,
        checkpoint_path=ckpt)

    summary['release'] = RELEASE
    summary['n_nodes'] = n_nodes
    summary['n_cells'] = n_cells
    summary['n_connected'] = n_connected
    summary['n_isolated'] = n_nodes - n_connected
    summary['edges_per_relation'] = n_edges
    summary['cap'] = args.cap
    summary['relations'] = args.relations
    summary['rgcn_layers'] = args.layers
    summary['epochs'] = args.epochs
    summary['largest_lineages'] = lineages
    summary['runtime_sec'] = round(time.time() - t0, 1)

    out_json = os.path.join(RESULTS, f'results_{args.tag}.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f'\nwrote {out_json}  ({summary["runtime_sec"]}s)', flush=True)

    print('\n=== SUMMARY ===')
    print(f"release        {summary['release']}")
    print(f"held-out       {held_out}  ({summary['n_test_cells']} cell lines)")
    print(f"nodes/cells    {n_nodes} / {n_cells}")
    print(f"R-GCN Spearman {summary['rgcn_spearman_mean']:.4f} "
          f"+/- {summary['rgcn_spearman_std']:.4f}")
    print(f"Flat  Spearman {summary['flat_spearman_mean']:.4f} "
          f"+/- {summary['flat_spearman_std']:.4f}")
    print(f"Wilcoxon       stat={summary['wilcoxon_stat']} "
          f"p={summary['wilcoxon_p']}")


if __name__ == '__main__':
    main()
