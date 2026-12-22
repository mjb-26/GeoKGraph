# RQ3 processed-data schemas

Put real intermediate files here.  RQ3 consumes the governed corpus from RQ1
and the validated ontology from RQ2.

## documents.jsonl (copied or symlinked from RQ1)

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

## chunks.jsonl (copied or symlinked from RQ1)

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

## ontology.json (copied or symlinked from RQ2)

The validated domain ontology used to guide extraction and validation.

```json
{
  "concepts": [
    {
      "id": "C0001",
      "label": "source rock",
      "aliases": ["烃源岩", "source rocks"],
      "domain": "D1",
      "depth": 2
    }
  ],
  "relations": [
    {"source": "C0001", "target": "C0002", "type": "is-a"}
  ]
}
```

## embeddings.parquet (copied or symlinked from RQ1)

Columns: `chunk_id` (str), `embedding` (list[float], dim=768 for BGE-M3).

## extract_*.jsonl (method predictions)

Each line is one chunk's extraction output from one method.  The canonical
filenames are defined in `configs/global.yaml` under `instance_methods`:

| Method | Filename |
|--------|----------|
| KGGen | `extract_kggen.jsonl` |
| GoLLIE | `extract_gollie.jsonl` |
| EDC | `extract_edc.jsonl` |
| Wikontic | `extract_wikontic.jsonl` |
| Unconstrained extraction | `extract_unconstrained.jsonl` |
| Full ontology, single prompt | `extract_full_ontology.jsonl` |
| Ontology sharding only | `extract_sharded.jsonl` |
| Sharding + generation constraints | `extract_gen_constraints.jsonl` |
| Sharding + post-hoc validation only | `extract_posthoc.jsonl` |
| GeoKGraph full method | `extract_geokgraph_full.jsonl` |

```json
{
  "chunk_id": "D1-DOC0001-CH0001",
  "domain": "D1",
  "method": "GeoKGraph_full",
  "entities": [
    {"mention": "quartz vein", "type": "geological_structure", "entity_id": "D1-E001"},
    {"mention": "granite", "type": "rock_type", "entity_id": "D1-E002"}
  ],
  "relations": [
    {
      "head": "D1-E001",
      "relation": "associated_with",
      "tail": "D1-E002",
      "provenance_chunk": "D1-DOC0001-CH0001"
    }
  ]
}
```

Required fields:

- `chunk_id` — must match the chunk id in `chunks.jsonl` and the gold file.
- `domain` — D1–D3.
- `method` — one of the ten method keys used by `eval_instance.py`.
- `entities` — list of dicts with `mention`, `type`, `entity_id`.
- `relations` — list of dicts with `head`, `relation`, `tail`, and optional
  `provenance_chunk`.

External baselines can be converted to this schema with
`scripts/instance_convert_baseline.py`.
