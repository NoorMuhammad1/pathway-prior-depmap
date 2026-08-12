# Pathway coverage results

Computed by `analysis/coverage.py`. Inputs are the current Reactome NCBI2Reactome mapping and the current HGNC protein-coding gene set. Re-running regenerates this file.

## Genome coverage

- Protein-coding genes (HGNC): 19273
- With at least one Reactome pathway: 11317 (58.7%)
- Isolated (no pathway context): 7956 (41.3%)

## Pathway density per covered gene

- Median pathways per gene: 6
- Mean pathways per gene: 12.3
- Max pathways per gene: 456

## Reactome human pathways

- Human pathways touching a coding gene: 2833
- Median pathway size: 15
- Mean pathway size: 49.1
- Max pathway size: 2598

## Reading

A pathway prior can only act on the 58.7% of coding genes that carry pathway context. The remaining 7956 isolated genes get no neighbour signal, so the graph model falls back to its self-connection there. That is why the protocol scores isolated and connected genes separately.
