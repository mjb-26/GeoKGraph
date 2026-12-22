# Processed-data schemas

Put real files here. Empty cells in `tab:dataset_stats` remain until these exist.

## documents.jsonl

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

## chunks.jsonl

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

## ontology.json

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

## instance_graph.json (RQ1 stats table)

Optional for retrieval. GraphRAG (`retrieval_graphrag.py`) can still consume it as an appendix runner; it is not a paper method.

```json
{
  "entities": [{"id": "E1", "type": "Formation", "label": "Nanhua Formation", "aliases": ["南华组"], "domain": "D1"}],
  "relations": [{"source": "E1", "target": "E2", "type": "overlies", "domain": "D1"}]
}
```

`label`/`aliases` on entities are used by the GraphRAG baseline
(`scripts/retrieval_graphrag.py`) for entity surface-form matching.

## embeddings.parquet

Columns: `chunk_id` (str), `embedding` (list[float], dim=768 for BGE-M3).

## concept_dictionary.json

Either ontology-shaped (`{"concepts": [...]}`) or:

```json
{
  "C0001": ["source rock", "烃源岩"]
}
```

## corpus_manifest.json (optional override for stats)

```json
{
  "D1": {
    "docs": 312,
    "chunks": 18456,
    "ontology_concepts": 1184,
    "ontology_relations": 2376,
    "instance_entities": 26742,
    "instance_relations": 38915
  }
}
```
