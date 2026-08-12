"""Pathway-coverage homework, run before any modelling.

Measures how much of the protein-coding genome carries Reactome pathway
context and how dense that context is. Genes with no pathway membership are
isolated nodes that a pathway prior cannot inform, so the size of that set
bounds what the method can do. The numbers here shape the modelling choices
and are reported honestly whichever way they fall.

Inputs are downloaded on first run and cached under data/. The Reactome file
is the current public NCBI2Reactome mapping, the HGNC file is the current
protein-coding gene set. Both are ignored by git; the committed artifact is
the summary written to analysis/coverage_results.md.
"""

import os
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')

REACTOME_URL = 'https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt'
HGNC_URL = ('https://storage.googleapis.com/public-download-files/hgnc/tsv/'
            'tsv/locus_types/gene_with_protein_product.txt')

REACTOME_FILE = os.path.join(DATA, 'NCBI2Reactome_All_Levels.txt')
HGNC_FILE = os.path.join(DATA, 'gene_with_protein_product.txt')
OUT_MD = os.path.join(HERE, 'coverage_results.md')


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f'cached  {os.path.basename(dest)} '
              f'({os.path.getsize(dest) / 1e6:.1f} MB)')
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f'downloading {url}')
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as f:
        f.write(r.read())
    print(f'saved   {os.path.basename(dest)} '
          f'({os.path.getsize(dest) / 1e6:.1f} MB)')


def load_protein_coding_entrez(path):
    """From the HGNC protein-coding file, collect Entrez ids."""
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        header = fh.readline().rstrip('\n').split('\t')
        try:
            col = header.index('entrez_id')
        except ValueError:
            col = header.index('NCBI Gene ID') if 'NCBI Gene ID' in header else None
        if col is None:
            raise ValueError('no entrez column in HGNC file')
        entrez = set()
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) <= col:
                continue
            v = parts[col].strip()
            if v:
                try:
                    entrez.add(int(float(v)))
                except ValueError:
                    continue
    return entrez


def load_reactome_human(path):
    """Return {entrez: set(pathway)} restricted to Homo sapiens."""
    gene2pathways = {}
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 6 or parts[5] != 'Homo sapiens':
                continue
            try:
                gene = int(parts[0])
            except ValueError:
                continue
            gene2pathways.setdefault(gene, set()).add(parts[1])
    return gene2pathways


def main():
    download(REACTOME_URL, REACTOME_FILE)
    download(HGNC_URL, HGNC_FILE)

    coding = load_protein_coding_entrez(HGNC_FILE)
    gene2pathways = load_reactome_human(REACTOME_FILE)

    covered = [g for g in coding if g in gene2pathways and gene2pathways[g]]
    isolated = [g for g in coding if g not in gene2pathways or not gene2pathways[g]]
    counts = np.array([len(gene2pathways[g]) for g in covered])

    # pathway sizes over protein-coding members only
    pathway2genes = {}
    for g in covered:
        for p in gene2pathways[g]:
            pathway2genes.setdefault(p, set()).add(g)
    sizes = np.array([len(v) for v in pathway2genes.values()])

    n_coding = len(coding)
    n_covered = len(covered)
    n_iso = len(isolated)
    pct = 100.0 * n_covered / n_coding if n_coding else 0.0

    lines = []
    lines.append('# Pathway coverage results')
    lines.append('')
    lines.append('Computed by `analysis/coverage.py`. Inputs are the current '
                 'Reactome NCBI2Reactome mapping and the current HGNC '
                 'protein-coding gene set. Re-running regenerates this file.')
    lines.append('')
    lines.append('## Genome coverage')
    lines.append('')
    lines.append(f'- Protein-coding genes (HGNC): {n_coding}')
    lines.append(f'- With at least one Reactome pathway: {n_covered} '
                 f'({pct:.1f}%)')
    lines.append(f'- Isolated (no pathway context): {n_iso} '
                 f'({100.0 - pct:.1f}%)')
    lines.append('')
    lines.append('## Pathway density per covered gene')
    lines.append('')
    lines.append(f'- Median pathways per gene: {int(np.median(counts))}')
    lines.append(f'- Mean pathways per gene: {counts.mean():.1f}')
    lines.append(f'- Max pathways per gene: {int(counts.max())}')
    lines.append('')
    lines.append('## Reactome human pathways')
    lines.append('')
    lines.append(f'- Human pathways touching a coding gene: {len(sizes)}')
    lines.append(f'- Median pathway size: {int(np.median(sizes))}')
    lines.append(f'- Mean pathway size: {sizes.mean():.1f}')
    lines.append(f'- Max pathway size: {int(sizes.max())}')
    lines.append('')
    lines.append('## Reading')
    lines.append('')
    lines.append(f'A pathway prior can only act on the {pct:.1f}% of coding '
                 f'genes that carry pathway context. The remaining {n_iso} '
                 f'isolated genes get no neighbour signal, so the graph model '
                 f'falls back to its self-connection there. That is why the '
                 f'protocol scores isolated and connected genes separately.')
    lines.append('')

    report = '\n'.join(lines)
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write(report)
    print('\n' + report)
    print(f'written {OUT_MD}')


if __name__ == '__main__':
    main()
