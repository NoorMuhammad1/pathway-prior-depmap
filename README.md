# pathway-prior-depmap

Pilot study on whether a curated pathway-graph inductive bias helps predict
cancer gene dependencies for tumour cell states held out during training.

This repository builds on the
[SBGN-PD BioCypher adapter](https://github.com/NoorMuhammad1/sbgn-pd-biocypher-adapter),
which turns curated pathway maps into a Biolink-typed knowledge graph.

## Status

Pilot run complete. The protocol was fixed in advance in
[`PREREGISTRATION.md`](PREREGISTRATION.md), the plan is in [`PLAN.md`](PLAN.md),
and the real numbers are in [`results/RESULTS.md`](results/RESULTS.md).

Headline. On the DepMap 24Q4 Public release, holding out the Lung lineage, the
pathway-graph R-GCN beats a parameter-matched flat baseline on out-of-distribution
gene-effect prediction, 0.166 versus 0.116 Spearman across ten seeds, Wilcoxon
p = 0.002. The gain concentrates on pathway-connected genes (+0.016) and
vanishes on isolated genes (-0.001), which points at pathway topology rather
than raw capacity. Full numbers, caveats, and limits are in the results file.

## The question

Give one model molecular features plus a pathway graph. Give a second model
the same features and a matched parameter count but no graph. Hold out an
entire lineage. Measure which predicts held-out dependencies better. The
protocol, including the pre-committed interpretations and the falsification
condition, is in `PREREGISTRATION.md`.

## Layout

```
PLAN.md              project plan
PREREGISTRATION.md   evaluation protocol, fixed before results
analysis/            reproducible coverage analysis (coverage.py, results)
src/                 graph construction, models, training, experiment runner
results/             per-seed outputs and the written-up findings
data/                downloaded inputs, gitignored
```

## Reproducing

```
pip install -r requirements.txt
python src/smoke_test.py                 # synthetic pipeline check, CPU, seconds
python analysis/coverage.py              # downloads Reactome + HGNC, coverage tables
python src/run_experiment.py --seeds 10 --epochs 30 --layers 1
```

The experiment reads the DepMap 24Q4 Public tables from `data/depmap/`
(`CRISPRGeneEffect.csv`, `OmicsExpressionProteinCodingGenesTPMLogp1.csv`,
`Model.csv`). The first run caches the parsed data and graph so later runs skip
the load.

## License

MIT. See `LICENSE`.
