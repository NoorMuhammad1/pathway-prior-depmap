# pathway-prior-depmap

Pilot study on whether a curated pathway-graph inductive bias helps predict
cancer gene dependencies for tumour cell states held out during training.

This repository builds on the
[SBGN-PD BioCypher adapter](https://github.com/NoorMuhammad1/sbgn-pd-biocypher-adapter),
which turns curated pathway maps into a Biolink-typed knowledge graph.

## Status

Planning stage. The question, approach, and expected outcomes are set out in
[`PLAN.md`](PLAN.md). The evaluation protocol is fixed in advance in
[`PREREGISTRATION.md`](PREREGISTRATION.md). Data collection, implementation,
and the experiment follow in the stages listed in the plan.

## The question

Give one model molecular features plus a pathway graph. Give a second model
the same features and a matched parameter count but no graph. Hold out an
entire lineage. Measure which predicts held-out dependencies better. The
protocol, including the pre-committed interpretations and the falsification
condition, is in `PREREGISTRATION.md`.

## Planned layout

```
PLAN.md              project plan (this stage)
PREREGISTRATION.md   evaluation protocol, fixed before results
analysis/            reproducible data-collection and coverage analysis
src/                 graph construction, models, training harness
data/                processed inputs and provenance notes
```

## License

MIT. See `LICENSE`.
