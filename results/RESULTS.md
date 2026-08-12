# Results

Real run on the DepMap 24Q4 Public release, executed under the protocol fixed
in [`PREREGISTRATION.md`](../PREREGISTRATION.md). No result here was tuned
after the fact. The raw per-seed numbers sit in `results_main.json` and the
per-seed checkpoints in `checkpoint_main.jsonl`.

## Setup as run

- Data. DepMap 24Q4 Public. CRISPRGeneEffect as target, expression
  (log2 TPM + 1) as the single node feature, Model.csv OncotreeLineage for the
  split.
- Nodes. 17,844 genes that are protein-coding and present in both the CRISPR
  and expression matrices. 9,070 carry Reactome pathway partners, 8,774 are
  isolated.
- Graph. Reactome co-membership, pathways capped at 100 members, banded into
  three coarse relation types by shared-pathway size. Edges per relation
  11,164 / 129,148 / 1,103,224.
- Models. A one-layer R-GCN with basis decomposition and a dependency head,
  against a flat multilayer perceptron on the same feature with no graph. The
  flat width was set by search so the two match on trainable parameters,
  1,223 versus 1,222.
- Held-out lineage. Lung, 123 cell lines, chosen before results were seen as
  the largest lineage. Training used the other 980 cell lines.
- Ten seeds, thirty epochs each, identical optimiser and budget for both
  models.

## Primary outcome

Spearman correlation between predicted and observed gene effect on the
held-out Lung lineage, averaged over ten seeds.

| Model | Spearman (mean) | Std |
|---|---|---|
| R-GCN (pathway graph) | 0.1661 | 0.0017 |
| Flat baseline (matched params) | 0.1156 | 0.0009 |

Wilcoxon signed-rank on the ten paired per-seed values gives W = 0,
p = 0.00195. Every seed favours the graph model, so the sign is consistent
and the paired test is at its most extreme for ten samples.

## Secondary outcome, where the gain lives

The preregistration asked whether any gain tracks pathway proximity rather
than capacity. It does.

| Subset | R-GCN | Flat | Difference |
|---|---|---|---|
| Connected genes (9,070) | 0.1550 | 0.1390 | +0.0160 |
| Isolated genes (8,774) | 0.0747 | 0.0761 | -0.0014 |

On genes with pathway partners the graph model pulls ahead. On isolated genes,
which have no neighbours to message from, the two models are the same within
noise. Mean squared error moves the same way, lower for the R-GCN on connected
genes (0.2355 versus 0.2413) and level on isolated genes. Since the parameter
counts match to a single weight, capacity cannot explain the connected-gene
gain. Pathway topology can.

## Honest reading

The pilot's headline pooled gain of about 0.05 Spearman is larger than the
0.016 measured inside the connected subset. That is because the primary metric
pools connected and isolated genes into one correlation, so it rewards a model
that also separates the two groups better, not only one that ranks within a
group better. The claim I stand behind is the narrower and better-controlled
one. A pathway prior gives a modest out-of-distribution lift that concentrates
on pathway-connected genes and disappears on isolated genes, with capacity
held fixed. That is the pattern a genuine topology effect should produce, and
it is the same pattern the synthetic smoke test was built to show, now
reproduced on real DepMap data.

## Limits

- One feature. Expression only. Copy number and mutation would give both
  models more to work with and might shrink or grow the gap.
- One hop, one held-out lineage. A single relational layer reads immediate
  pathway neighbours, and Lung is one held-out state. Other lineages and
  deeper message passing are the obvious next runs.
- Co-membership edges. These stand in for the reaction-role typed edges the
  SBGN-PD BioCypher adapter emits. The typed-edge version is the point of the
  larger project, not of this pilot.
- The 8,774 isolated genes are 41 percent of the node set. A pathway prior
  cannot help them, which bounds how far this direction can carry on its own.
