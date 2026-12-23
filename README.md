# GeoKGraph

**Quality-Gated Knowledge Graph Construction for Geoscientific Question Answering**

GeoKGraph builds a knowledge graph from geoscientific literature. It checks candidate concepts against source passages, validates relations against an ontology and retrieves graph relations together with their supporting passages. A final check can withhold an answer when the retrieved evidence is insufficient.

This repository accompanies the GeoKGraph manuscript. The study covers petroleum systems (D1), global copper–gold deposits (D2) and fault and basin tectonics (D3).

## Repository guide

The repository contains research code, benchmark inputs and selected summaries from the manuscript. Each notebook displays the tables and metrics for its research question.

| Directory | Topic | Resources |
| --- | --- | --- |
| [RQ1](rq1/) | Concept annotation and evidence retrieval | [Dataset](rq1/results/tables/T_dataset_core.md) · [Query outcomes](rq1/results/metrics/claim_h2h_hybrid_vs_geokgraph.csv) |
| [RQ2](rq2/) | Ontology inventory and acceptance | [Inventory](rq2/results/tables/T_rq2_inventory.md) · [Acceptance](rq2/results/tables/T_rq2_ontology.md) · [Differences](rq2/results/tables/T_rq2_contrasts.md) |
| [RQ3](rq3/) | Entity extraction and typing | [Instance graphs](rq3/results/tables/T_rq3_instance.md) |
| [RQ4](rq4/) | Question answering across six systems | [Benchmark](rq4/data/gold/qa/) · [Methods](rq4/results/tables/T_rq4_baselines.md) |
| [RQ5](rq5/) | Selective answering | [Answer coverage](rq5/results/tables/T_rq5_three_scenarios.md) |

## Getting started

Use Python 3.10 or later. To calculate differences between the reported acceptance rates, run this command from the repository root.

    python rq2/scripts/describe_contrasts.py

Each research directory has a requirements file. To view the question-answering scorer options, run these commands from the repository root.

    cd rq4
    python -m pip install -r requirements.txt
    python -m scripts.score_rq4 --help

## Evaluation inputs

The [QA scorer](benchmark_scoring.py) uses benchmark references, predictions and passage `text`. Store passages in `rq4/data/processed/{domain}/chunks_{domain}.jsonl` with `chunk_id` and `text` fields. The [instance evaluator](rq3/scripts/eval_instance_real.py) reads reference annotations from `rq3/data/gold/instance/{domain}.jsonl`. Replace `{domain}` with D1, D2 or D3.

For end-to-end runs, configure the corpus, embeddings, graph exports and model services. Set credentials through local environment variables. Use a separate `results/runs` directory for each experiment.

## Citation and rights

The original software is available under the [MIT License](LICENSE). See [citation metadata](CITATION.cff) for the manuscript authors and title. See the [rights notice](RIGHTS.md) for the scope of this release.
