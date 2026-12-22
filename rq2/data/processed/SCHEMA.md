# RQ2 processed-data schemas

RQ2 consumes the RQ1 freeze. Put symlinks and seeds here. Dataset-stat
counts come from `rq1/scripts/collect_dataset_stats.py` (already filled for
D1–D3).

Paper domains: **D1 Petroleum, D2 Global Cu-Au, D3 Fault and Basin Tectonics**.

## documents.jsonl (from RQ1 `dX_processed/documents_DX.jsonl`)

```json
{
  "domain": "D1",
  "doc_id": "D1-DOC0001",
  "title": "Basin evolution of ...",
  "pages": 12,
  "native": true,
  "language": "en",
  "text": "full extracted text ..."
}
```

## chunks.jsonl (from RQ1 `dX_processed/chunks_DX.jsonl`)

```json
{
  "chunk_id": "D1-DOC0001-CH0001",
  "domain": "D1",
  "doc_id": "D1-DOC0001",
  "text": "chunk text ...",
  "language": "en",
  "ocr_quality": "high",
  "figure_derived": false
}
```

## abc_DX.jsonl (from RQ1 `results/runs/DX/abc_full.jsonl`)

Evidence layer A. Do not retag in RQ2.

```json
{
  "chunk_id": "D1-DOC0001-CH0001",
  "concepts": ["D1-C00024"],
  "variant": "Full_ABC"
}
```

## ontology_seed.jsonl

One seed ontology per line, per domain. After Phase 1 every row must be the
Neo4j export (D1 217/351, D2 867/977, D3 149/2211).

```json
{
  "domain": "D1",
  "concepts": [
    {"id": "C0001", "label_en": "geological_object", "label_zh": "地质体"}
  ],
  "relations": [
    {"source": "C0002", "target": "C0001", "type": "is-a"}
  ]
}
```

## ontology_*.jsonl (artifact-level predictions)

Canonical files under `results/runs/` (live) or `results/runs/DX/` (per domain):

- `ontology_ontogen.jsonl`
- `ontology_autoschemakg.jsonl`
- `ontology_llm_only.jsonl`
- `ontology_corpus_grounded_no_constraints.jsonl`
- `ontology_geokgraph_full.jsonl`

LLMs4OL is cite-only and is not a live campaign file.

```json
{
  "artifact_id": "ONT-D1-0001",
  "domain": "D1",
  "method": "GeoKGraph_full",
  "artifact_type": "concept",
  "label_en": "source rock",
  "label_zh": "烃源岩",
  "parent_concept": "geological_object",
  "source": null,
  "target": null,
  "relation_type": null,
  "support_chunks": ["D1-DOC017-CH0042"],
  "expert_accept": true,
  "redundant_with": null,
  "hierarchy_valid": true
}
```

Artifact types: `concept`, `relation`, `taxonomy_relation`, `axiom`
(plus `definition` / `attribute` if emitted by the five-stage constructor).

- `support_chunks`: chunk ids that justify the artifact. Empty for LLM-only.
  Adapters never invent evidence ids.
- `expert_accept`: acceptance decision, or `null` if unjudged. The annotation record identifies the judge type.
- `redundant_with`: subsuming concept, or `null`.
- `hierarchy_valid`: `false` if the artifact would cycle the is-a hierarchy.
- `relation_type`: use `is-a` for LLMs4OL taxonomy edges.

Metric denominators:

- Corpus support and redundancy: `concept` records only.
- Acceptance: judged types supported by that method. Externals
  score `concept` and `relation` only; axioms are ablation-only.
- Camera-ready files must cover **D1–D3** before averaging. The archived D2
  pilot is not mixed in.

## embeddings.parquet (from RQ1 `dX_processed/embeddings_DX.parquet`)

Columns: `chunk_id` (str), `embedding` (list[float], **dim=1024** for BGE-M3).
`concept_embeddings.parquet` uses the same dim.
