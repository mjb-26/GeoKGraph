| Baseline           | Description                                                                        |
|:-------------------|:-----------------------------------------------------------------------------------|
| LLM-only           | No retrieval; relies entirely on parametric knowledge.                             |
| Document RAG       | BM25 + dense retrieval over $\mathcal{C}$; no graph structure.                     |
| Microsoft GraphRAG | Community summaries on D1 and D3 \cite{edge2024graphrag}.        |
| HippoRAG 2           | PPR-based associative memory over constructed KGs \cite{gutierrez2024hipporag}.    |
| TripleRAG          | Triple retrieval over $\mathcal{U}$ only; no document fusion (ablation).           |
| GeoKGraph          | Full pipeline (proposed method).                                                   |
