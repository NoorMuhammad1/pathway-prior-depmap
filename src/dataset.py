"""Load and align DepMap tables to the pathway graph.

The pilot predicts CRISPR gene effect from a gene's own molecular state and,
for the graph model, its pathway neighbours' state. Features are expression
(log2 TPM + 1). The target is Chronos gene effect, more negative meaning a
stronger dependency. Lineage labels come from Model.csv and drive the
out-of-distribution split.

Node set is the set of genes that are protein-coding, screened in
CRISPRGeneEffect, and measured in the expression matrix, so every node has a
feature and a target where the target is observed. Standardisation is left to
the training harness so it can be fit on training cell lines only.

DepMap column headers look like "SOX10 (6663)". The Entrez id in parentheses
is the join key to Reactome and HGNC.
"""

import re
import numpy as np
import pandas as pd

_ENTREZ = re.compile(r'\((\d+)\)\s*$')


def parse_entrez(columns):
    """From gene columns like 'TP53 (7157)' return a dict col_name -> entrez."""
    out = {}
    for c in columns:
        m = _ENTREZ.search(str(c))
        if m:
            out[c] = int(m.group(1))
    return out


def load_matrix(path):
    """Load a DepMap cell-line-by-gene matrix indexed by model id."""
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df


def load_model_lineages(path):
    """Return a Series ModelID -> OncotreeLineage from Model.csv."""
    df = pd.read_csv(path)
    id_col = 'ModelID' if 'ModelID' in df.columns else df.columns[0]
    lin_col = 'OncotreeLineage'
    if lin_col not in df.columns:
        raise ValueError('Model.csv has no OncotreeLineage column')
    s = df.set_index(df[id_col].astype(str))[lin_col]
    return s


def load_depmap(crispr_path, expression_path, model_path,
                protein_coding_entrez):
    """Align CRISPR, expression, and lineage onto a shared node and cell set.

    protein_coding_entrez is a set of Entrez ids restricting the node set.

    Returns a dict with:
      node_genes  ordered list of Entrez ids (graph node order)
      cell_lines  ordered list of ModelIDs
      X           float32 [cells, nodes, 1] expression (raw, unstandardised)
      Y           float32 [cells, nodes] gene effect, NaN where unobserved
      lineage     object array [cells] OncotreeLineage per cell line
    """
    crispr = load_matrix(crispr_path)
    expr = load_matrix(expression_path)
    lineages = load_model_lineages(model_path)

    crispr_entrez = parse_entrez(crispr.columns)
    expr_entrez = parse_entrez(expr.columns)

    # invert to entrez -> column name
    crispr_by_e = {e: c for c, e in crispr_entrez.items()}
    expr_by_e = {e: c for c, e in expr_entrez.items()}

    node_entrez = sorted(
        set(crispr_by_e) & set(expr_by_e) & set(protein_coding_entrez)
    )
    if not node_entrez:
        raise ValueError('no genes shared across CRISPR, expression, coding set')

    cell_lines = [m for m in crispr.index
                  if m in expr.index and m in lineages.index]
    cell_lines = sorted(set(cell_lines))
    if not cell_lines:
        raise ValueError('no cell lines shared across CRISPR, expression, model')

    crispr_cols = [crispr_by_e[e] for e in node_entrez]
    expr_cols = [expr_by_e[e] for e in node_entrez]

    y = crispr.loc[cell_lines, crispr_cols].to_numpy(dtype=np.float32)
    x = expr.loc[cell_lines, expr_cols].to_numpy(dtype=np.float32)

    return {
        'node_genes': node_entrez,
        'cell_lines': cell_lines,
        'X': x[:, :, None],                      # [cells, nodes, 1]
        'Y': y,                                  # [cells, nodes]
        'lineage': lineages.loc[cell_lines].to_numpy(),
    }


def largest_lineages(lineage_array, k=6, min_count=15):
    """Return the k most common lineages with at least min_count cell lines."""
    vals, counts = np.unique(lineage_array.astype(str), return_counts=True)
    order = np.argsort(-counts)
    out = []
    for i in order:
        if counts[i] >= min_count and vals[i] not in ('nan', 'None', ''):
            out.append((vals[i], int(counts[i])))
        if len(out) >= k:
            break
    return out


def lineage_ood_split(lineage_array, held_out):
    """Boolean train/test masks over cell lines for one held-out lineage."""
    lin = lineage_array.astype(str)
    test = lin == held_out
    train = ~test
    return train, test
