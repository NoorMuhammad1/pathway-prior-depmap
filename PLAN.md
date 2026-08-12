# Project plan

Pilot study. Does a curated pathway-graph inductive bias help predict cancer
gene dependencies for tumour cell states that a model has not seen during
training. This document is written before the experimental work starts and
sets out the question, the approach, the expected outcomes, and the stages of
work. The evaluation protocol is fixed separately in `PREREGISTRATION.md`.

## Motivation

Cancer dependency maps such as DepMap read a cell line's molecular state and
return a per-gene essentiality score. Most predictors treat the molecular
features as a flat vector. That discards a structure the biology already
carries, which is that genes sit inside pathways and act through their
neighbours. Screen coverage is also uneven. Rare lineages and transitional
states sit in a thin tail where a flat model trained on the dense part of the
map has little reason to extrapolate. The question this pilot asks is whether
handing the model curated pathway topology, rather than making it rediscover
that topology from features, helps most precisely in that thin tail.

## Research question

Given a model that predicts gene dependency from cell-state features, does a
second model with the same features plus an explicit pathway graph as an
inductive bias predict held-out dependencies in under-screened tumour cell
states more accurately than the parameter-matched baseline.

## Approach

1. Coverage first. Before any modelling, measure how much of the
   protein-coding genome carries pathway context in the current Reactome
   release, and how dense that context is. Genes with no pathway membership
   are isolated nodes that a graph prior cannot inform, so the size of that
   isolated set bounds what the method can do. This step is honest homework
   that shapes the modelling choices.

2. Pathway graph. Build a typed graph over genes from Reactome, keyed on
   Entrez ids. Node set is the covered protein-coding genes. This pilot uses
   pathway co-membership edges with a coarse relation type, standing in for
   the reaction-role typed edges (consumption, production, catalysis,
   modulation, complex-membership) that the SBGN-PD BioCypher adapter emits.

3. Models. An R-GCN with basis decomposition over the typed graph, molecular
   state attached as node features on gene nodes, versus a flat multilayer
   perceptron on the same features with no graph. The flat baseline's width
   is chosen so its trainable parameter count matches the R-GCN, so a graph
   win cannot be explained by extra capacity alone.

4. Transfer test. Hold out an entire lineage as the out-of-distribution test
   set. Train on the rest. Score under the preregistered protocol. The data
   is the DepMap 24Q4 Public release, expression as node features and Chronos
   gene effect as the target.

## Expected outcomes

Three outcomes are possible and all are worth reporting.

- The pathway prior helps out of distribution. The graph model beats the
  matched baseline on held-out lineages, and the gain concentrates on
  pathway-dense genes.
- The pathway prior does not help. The matched baseline closes the gap, which
  would suggest the topology contributes a fixed smoothing effect rather than
  transferable structure.
- Inconclusive. Seeds disagree in direction, and the design needs to change.

The honest prior is uncertainty. Related graph-on-DepMap work has shown mixed
results, so a null is a real possibility and the preregistration commits to
reporting one.

## Stages of work

1. Planning and preregistration. This document and the protocol. (this stage)
2. Data collection. Download and process Reactome and the HGNC gene set,
   record provenance, produce the coverage tables.
3. Implementation. Build the typed-graph constructor, the R-GCN with batched
   message passing across cell lines, the flat baseline, and the
   lineage-held-out split. Verify on a synthetic smoke test.
4. Experiment. Wire the DepMap tables, run the preregistered protocol across
   seeds, record raw outputs.
5. Verification and any fine-tuning. Check the results, inspect failure
   modes, adjust only what the protocol allows, re-run.
6. Results. Compile the numbers, write the findings, note limits.

## Success criteria

The pilot succeeds if it produces an honest, reproducible answer to the
research question on real data, whichever way the answer falls. It does not
need the graph model to win. It needs the comparison to be clean, the
baseline to be a fair parameter-matched control, and the coverage limits to
be stated plainly.

## Environment

Development and the pilot run target a single workstation (Intel i7-10750H,
32 GB RAM, GTX 1650). Message passing is vectorized across cell lines through
a shared sparse adjacency so the run stays within a laptop budget. GPU is
optional for the pilot scale.
