# RQ5 processed data (D1–D3 freeze)

Condition-local trees live under `data/processed/cascade/<condition>/D{1,2,3}/`.
The clean condition reads `rq4/data/processed` directly. Write derived files under the condition directory.

RQ5 reads the shared benchmark directly from `rq4/data/gold/qa/D{1,2,3}.jsonl`.

| Condition | What changes | Domains |
|-----------|----------------|---------|
| clean | nothing; RQ4 GeoKGraph store | D1–D3 |
| l2_off | `ontology_*.json` from RQ2 LLM-only | D1–D3 |
| l1_off | synthetic ungoverned chunks + new embeddings + span map | D1 |
| l3_off | calibrated triple noise + new/partial triple embeddings | D1, D2 |
| l1_l2 | L1 chunks + ontology expanded from degraded D1 chunks (no Valid()) | D1 |
| l1_l2_l3 | L1 chunks + L1L2 ontology + L3 D1 triples | D1 |

L1 is a controlled stress test, not authentic raw OCR.
L3 is calibrated from RQ3 unconstrained (400 chunks/domain), not a full-corpus re-extract.
L3 invalid triples are **hard-rejected** in GeoKGraph (`SVR_post=0`); the L3 bundle undoes that filter.
