# Instance-graph construction results (D1–D3)

Best results are **bold**; second-best are *italic*.

## Average across D1–D3 (n = 1,200 chunks)

| Method | Entity F1 ↑ | Type Acc ↑ |
|--------|------------:|-----------:|
| *External baseline* | | |
| EDC (OIE only) | 0.275 | N/A |
| *GeoKGraph ablations* | | |
| Unconstrained extraction | *0.553* | 0.029 |
| Full ontology, single prompt | 0.492 | *0.708* |
| Ontology sharding only | 0.362 | 0.537 |
| Sharding + generation constraints | 0.300 | 0.573 |
| Sharding + post-hoc validation | 0.370 | 0.544 |
| GeoKGraph full (ours) | **0.616** | **0.736** |
