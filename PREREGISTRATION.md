# Preregistration

This document fixes the analysis plan before any full training run on real
DepMap data. It follows the same preregistration discipline used in the
SBGN-PD R-GCN link-prediction sketch. Committing the protocol first keeps the
comparison honest and stops the result from being tuned into existence.

Committed 2026-08-12.

## Question

Does a pathway-graph inductive bias improve out-of-distribution prediction of
cancer gene dependencies for tumour cell states that are held out by lineage,
compared with a parameter-matched model that sees the same molecular features
but no graph?

## Data

- Dependencies. DepMap CRISPRGeneEffect matrix (gene effect per cell line and
  gene), DepMap 24Q4 Public release. More negative means stronger dependency.
- Features. DepMap OmicsExpressionProteinCodingGenesTPMLogp1 matrix, same
  release, log2 TPM + 1 expression attached to gene nodes.
- Lineage labels. DepMap Model.csv, OncotreeLineage field.
- Pathway graph. Reactome human pathways (current release, downloaded
  2026-08-12), restricted to protein-coding genes present in the graph. Edges
  are pathway co-membership with a coarse relation type in this pilot,
  banded into three by shared-pathway size, standing in for the reaction-role
  typed edges that the SBGN-PD BioCypher adapter emits.

## Models

- Graph model. R-GCN encoder with basis decomposition (Schlichtkrull et al.
  2018) over the typed pathway graph, molecular state attached as node
  features on gene nodes, followed by a dependency-prediction head.
- Control. A flat multilayer perceptron on the same node features with no
  graph. Its hidden width is chosen by search so its trainable parameter
  count matches the R-GCN within a small tolerance. This isolates the effect
  of topology from the effect of raw capacity.

## Split

One lineage is held out in full as the out-of-distribution test set. Training
uses all other lineages. The held-out lineage is chosen before results are
seen, from the larger lineages so the test set is not tiny.

## Primary outcome

Spearman correlation between predicted and observed gene effect on the
held-out lineage, averaged across ten seeds.

## Secondary outcomes

- Mean squared error on the held-out lineage.
- The same two metrics on the isolated-node subset (genes with no pathway
  context) versus the well-connected subset, to see whether any gain tracks
  pathway proximity rather than capacity.

## Statistical test

Wilcoxon signed-rank test on the paired per-seed primary outcomes of the two
models, ten seeds, two-sided.

## Pre-committed interpretations

- Effect. If the graph model's mean out-of-distribution Spearman exceeds the
  control by a margin that the signed-rank test supports, the pathway prior
  helps in this setting.
- No effect. If the signed-rank test does not support a difference, the
  pathway prior does not help here, and that will be reported as the finding.
- Inconclusive. If seeds disagree in direction with no consistent sign, the
  comparison is inconclusive and needs a larger or different design.

## What would change the conclusion

If the isolated-node analysis shows gains only on well-connected genes, the
claim narrows to pathway-dense regions rather than the whole gene set. If the
control closes the gap once given more data, the topology contributes a fixed
smoothing prior rather than transferable structure, and the write-up will say
so.
