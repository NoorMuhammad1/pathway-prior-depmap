"""Build a typed pathway graph over genes from Reactome.

Nodes are genes keyed on Entrez id. Edges are pathway co-membership. Two
genes that both appear in the same Reactome pathway get an edge. The edge is
undirected and stored both ways. Very large pathways are capped, since a
pathway with several hundred members would otherwise dominate the edge set
with one dense clique and wash out the local structure the pilot cares about.

Relation type is a coarse stand-in for the reaction-role edges the SBGN-PD
BioCypher adapter emits (consumption, production, catalysis, modulation,
complex-membership). Here the coarse type is the size band of the shared
pathway, small, medium, or large, split at tertiles of pathway size. This
keeps the R-GCN machinery exercised with more than one relation while staying
honest about the fact that these are co-membership edges, not curated
reaction roles.

Adjacencies are returned as per-relation row-normalised sparse CSR tensors,
normalising by per-relation in-degree the way the R-GCN paper does.
"""

import numpy as np
import torch


def load_reactome_gene_pathway(path, species='Homo sapiens'):
    """Read NCBI2Reactome_All_Levels.txt and return {entrez_id: set(pathway_id)}.

    The file is tab-separated with no header. Columns are NCBI gene id,
    Reactome stable id, url, event name, evidence code, species.
    """
    gene2pathways = {}
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 6:
                continue
            if parts[5] != species:
                continue
            gene_raw, pathway = parts[0], parts[1]
            try:
                gene = int(gene_raw)
            except ValueError:
                continue
            gene2pathways.setdefault(gene, set()).add(pathway)
    return gene2pathways


def pathway_to_genes(gene2pathways):
    """Invert to {pathway_id: set(entrez_id)}."""
    pathway2genes = {}
    for gene, pathways in gene2pathways.items():
        for p in pathways:
            pathway2genes.setdefault(p, set()).add(gene)
    return pathway2genes


def size_band_edges(pathway2genes, node_index, max_pathway_size=100,
                    num_relations=3):
    """Build co-membership edges restricted to nodes in node_index.

    node_index maps entrez id -> row index in the graph. Only pathways with
    at most max_pathway_size members (after restricting to node_index) produce
    edges. Relation id is the tertile band of the restricted pathway size.

    Returns a list of (row, col) int arrays, one per relation, already made
    symmetric and de-duplicated per relation.
    """
    # Restrict each pathway to genes that are graph nodes, drop over-cap ones.
    restricted = []
    for genes in pathway2genes.values():
        members = [node_index[g] for g in genes if g in node_index]
        if 2 <= len(members) <= max_pathway_size:
            restricted.append(sorted(members))
    if not restricted:
        raise ValueError('no pathways survived the node restriction and cap')

    sizes = np.array([len(m) for m in restricted])
    # Tertile thresholds over surviving pathway sizes give the coarse bands.
    if num_relations > 1:
        quantiles = np.quantile(sizes, np.linspace(0, 1, num_relations + 1))
        thresholds = quantiles[1:-1]
    else:
        thresholds = np.array([])

    def band_of(sz):
        return int(np.searchsorted(thresholds, sz, side='right'))

    n = len(node_index)
    per_relation_pairs = [set() for _ in range(num_relations)]
    for members in restricted:
        rel = band_of(len(members))
        bucket = per_relation_pairs[rel]
        for a in range(len(members)):
            ia = members[a]
            for b in range(a + 1, len(members)):
                ib = members[b]
                # store as a single ordered key, symmetrise at tensor build
                bucket.add(ia * n + ib)

    edges = []
    for bucket in per_relation_pairs:
        if not bucket:
            edges.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)))
            continue
        keys = np.fromiter(bucket, dtype=np.int64, count=len(bucket))
        rows = keys // n
        cols = keys % n
        # symmetrise
        r = np.concatenate([rows, cols])
        c = np.concatenate([cols, rows])
        edges.append((r, c))
    return edges


def to_sparse_adjacencies(edges, num_nodes, add_self_loops=False):
    """Turn per-relation (row, col) arrays into row-normalised CSR tensors.

    Normalisation divides each row by its per-relation degree, matching the
    1/c_{i,r} term in the R-GCN update. Relations with no edges still return a
    valid empty sparse tensor so the layer can iterate uniformly.
    """
    adjacencies = []
    for (rows, cols) in edges:
        if add_self_loops:
            loop = np.arange(num_nodes, dtype=np.int64)
            rows = np.concatenate([rows, loop])
            cols = np.concatenate([cols, loop])
        if len(rows) == 0:
            idx = torch.zeros((2, 0), dtype=torch.long)
            vals = torch.zeros(0, dtype=torch.float32)
            a = torch.sparse_coo_tensor(idx, vals, (num_nodes, num_nodes)).coalesce()
            adjacencies.append(a.to_sparse_csr())
            continue
        deg = np.bincount(rows, minlength=num_nodes).astype(np.float32)
        deg[deg == 0] = 1.0
        vals = (1.0 / deg[rows]).astype(np.float32)
        idx = torch.from_numpy(np.vstack([rows, cols]))
        a = torch.sparse_coo_tensor(idx, torch.from_numpy(vals),
                                    (num_nodes, num_nodes)).coalesce()
        adjacencies.append(a.to_sparse_csr())
    return adjacencies


def build_graph(gene2pathways, node_genes, max_pathway_size=100,
                num_relations=3):
    """Full build. node_genes is an ordered list of entrez ids (the node set).

    Returns (adjacencies, node_index, degree) where degree is the total number
    of undirected co-membership partners per node across all relations, used
    to separate isolated from well-connected nodes in the analysis.
    """
    node_index = {g: i for i, g in enumerate(node_genes)}
    pathway2genes = pathway_to_genes(gene2pathways)
    edges = size_band_edges(pathway2genes, node_index,
                            max_pathway_size=max_pathway_size,
                            num_relations=num_relations)
    adjacencies = to_sparse_adjacencies(edges, len(node_genes))

    degree = np.zeros(len(node_genes), dtype=np.int64)
    for (rows, _cols) in edges:
        if len(rows):
            degree += np.bincount(rows, minlength=len(node_genes))
    # each undirected edge was stored both ways, so degree counts partners
    return adjacencies, node_index, degree, edges
