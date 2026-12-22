# Induced ontology inventory (D1–D3)

Manuscript supplement. Concepts (C), relations (R), and axioms (A). AutoSchemaKG emits no axioms.

| Method | D1 C | D1 R | D1 A | D2 C | D2 R | D2 A | D3 C | D3 R | D3 A |
|--------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| OntoGen | 120 | 2 | -- | 120 | 16 | -- | 120 | 0 | -- |
| AutoSchemaKG | 120 | 60 | -- | 120 | 60 | -- | 120 | 60 | -- |
| LLM-only | 46 | 29 | 10 | 120 | 60 | 20 | 25 | 15 | 5 |
| Grounded, unconstrained | 48 | 24 | 7 | 120 | 60 | 20 | 29 | 15 | 5 |
| GeoKGraph full | 39 | 24 | 7 | 88 | 60 | 20 | 22 | 15 | 5 |

Validation on the shared grounded pool: 197 concepts and 328 artifacts before `Valid()`, 149 concepts and 280 artifacts after. Relations and axioms are unchanged (D1 24/7, D2 60/20, D3 15/5). Removed concepts: D1 9, D2 32, D3 7.
