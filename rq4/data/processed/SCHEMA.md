# RQ4 Processed Data Schemas

This document describes the input files that RQ4 consumes from upstream RQs and
any intermediate files it produces.

## Inputs (reused from RQ1–RQ3)

### `chunks.jsonl`

One JSON object per line, produced by RQ1.

```json
{
  "chunk_id": "D3-DOC044-CH0102",
  "domain": "D3",
  "doc_id": "D3-DOC044",
  "text": "...",
  "language": "en",
  "is_figure_derived": false,
  "page_range": [12, 13]
}
```

### `embeddings.parquet`

Chunk embedding matrix produced by RQ1.  Index or `chunk_id` column must align
with `chunks.jsonl`.

### `ontology.json`

Validated ontology produced by RQ2.

```json
{
  "domain": "D3",
  "concepts": [
    {"id": "C1", "label": "quartz vein", "parent": "C0"}
  ],
  "relations": [
    {"id": "R1", "label": "associated_with", "domain": ["C1"], "range": ["C2"]}
  ]
}
```

### `instance_graph_geokgraph.jsonl`

Instance graph produced by RQ3.

```json
{
  "chunk_id": "D3-DOC044-CH0102",
  "domain": "D3",
  "entities": [
    {"entity_id": "E991", "mention": "quartz vein", "type": "geological_structure"}
  ],
  "relations": [
    {"head": "E991", "relation": "associated_with", "tail": "E992"}
  ]
}
```

### `universal_triples.jsonl`

Cross-domain universal triples produced by RQ1/RQ3.

```json
{
  "triple_id": "UT-001",
  "head": "quartz vein",
  "relation": "associated_with",
  "tail": "gold mineralization",
  "provenance_chunks": ["D3-DOC044-CH0102"],
  "domains": ["D3"]
}
```

## Outputs

### `data/gold/qa/D{1..3}.jsonl`

Adjudicated QA benchmark, one question per line.

```json
{
  "question_id": "QA-D3-MUL017",
  "domain": "D3",
  "question_type": "multi-hop",
  "question": "What structural controls are associated with hydrothermal alteration in this belt?",
  "gold_answer": "...",
  "required_evidence_chunks": ["D3-DOC044-CH0102", "D3-DOC051-CH0007"],
  "target_entities": ["E991", "E992"],
  "minimum_reasoning_depth": 3,
  "rubric": {
    "accuracy": "0-1",
    "faithfulness": "0-1",
    "citation_correctness": "0-1"
  }
}
```

Allowed `question_type` values: `factual`, `multi-hop`, `comparative`, `synthesis`.

### `results/runs/qa_*.jsonl`

Per-method prediction files.  One record per question.  The canonical filenames
are defined in `configs/global.yaml` under `qa_methods`:

| Method | Filename |
|--------|----------|
| LLM-only | `qa_llm_only.jsonl` |
| Document RAG | `qa_document_rag.jsonl` |
| Microsoft GraphRAG | `qa_microsoft_graphrag.jsonl` |
| LightRAG | `qa_lightrag.jsonl` |
| HippoRAG | `qa_hipporag.jsonl` |
| PathRAG | `qa_pathrag.jsonl` |
| KAG | `qa_kag.jsonl` |
| TripleRAG | `qa_triplerag.jsonl` |
| GeoKGraph | `qa_geokgraph.jsonl` |

```json
{
  "question_id": "QA-D3-MUL017",
  "domain": "D3",
  "method": "GeoKGraph",
  "question_type": "multi-hop",
  "answer": "...",
  "citations": ["D3-DOC044-CH0102", "D3-DOC051-CH0007"],
  "latency_s": 4.3,
  "accuracy": 0.75,
  "faithfulness": 0.82,
  "citation_precision": 0.88
}
```

For real runs the score fields may be omitted; they are recomputed by the
`eval_*` scripts against the gold benchmark.  External baselines can be
converted to this schema with `scripts/qa_convert_baseline.py`.

### `results/runs/qa_metrics.csv`

Aggregate summary table with one row per method and columns:

- `method`
- `Factual`, `Multi_hop`, `Comparative`, `Synthesis`
- `Faithfulness`, `Citation_P`, `Latency_s`
