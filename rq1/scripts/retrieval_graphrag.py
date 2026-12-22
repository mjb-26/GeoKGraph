"""GraphRAG-style baseline: entity/community graph-guided retrieval."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Set

from scripts.utils import read_jsonl, result_path


def load_instance_graph(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def expand_entities(query_label: str, graph: dict, hops: int = 1) -> Set[str]:
    """Return surface forms of entities matching the query plus 1-hop neighbours."""
    entities = {e["id"]: e for e in graph.get("entities", [])}
    ql = query_label.lower()
    seeds = {
        eid
        for eid, e in entities.items()
        if ql and (ql in (e.get("label", "") or "").lower() or (e.get("label", "") or "").lower() in ql)
    }

    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for rel in graph.get("relations", []):
        adjacency[rel["source"]].add(rel["target"])
        adjacency[rel["target"]].add(rel["source"])

    matched = set(seeds)
    if hops >= 1:
        for eid in seeds:
            matched |= adjacency.get(eid, set())

    forms: Set[str] = set()
    for eid in matched:
        e = entities.get(eid)
        if not e:
            continue
        if e.get("label"):
            forms.add(e["label"])
        forms.update(e.get("aliases", []))
    return {f for f in forms if f}


def run_real(
    queries_path: Path,
    graph_path: Path,
    chunks_path: Path,
    embeddings_path: Path,
    output: Path,
    k: int,
) -> None:
    graph = load_instance_graph(graph_path)
    queries = read_jsonl(queries_path)
    chunks = read_jsonl(chunks_path)
    if not queries or not chunks:
        raise ValueError("Queries or chunks are empty.")
    chunk_ids = [c["chunk_id"] for c in chunks]
    texts_l = [(c.get("text") or "").lower() for c in chunks]

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for q in queries:
            qtext = q.get("query_text") or q.get("concept_label") or q.get("concept_id", "")
            forms = {x.lower() for x in expand_entities(qtext, graph)}

            domain = q.get("domain")
            scored = []
            for cid, text in zip(chunk_ids, texts_l):
                coverage = sum(1 for form in forms if form in text)
                score = float(coverage)
                scored.append((cid, score))

            scored.sort(key=lambda x: (-x[1], x[0]))
            ranked = [cid for cid, s in scored if s > 0]
            if len(ranked) < k:
                remainder = [cid for cid, s in scored if s <= 0]
                ranked.extend(remainder[: k - len(ranked)])
            if domain:
                domain_chunks = {c["chunk_id"] for c in chunks if c.get("domain") == domain}
                if domain_chunks:
                    in_domain = [c for c in ranked if c in domain_chunks]
                    ranked = in_domain if in_domain else ranked

            for rank, cid in enumerate(ranked[:k], start=1):
                f.write(
                    json.dumps(
                        {"query_id": q["query_id"], "chunk_id": cid, "rank": rank, "method": "GraphRAG"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"GraphRAG baseline run written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG-style graph-guided retrieval baseline.")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--instance-graph", default="data/processed/instance_graph.json")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings.parquet")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "run_graphrag.jsonl")
    queries_path = Path(args.queries)
    graph_path = Path(args.instance_graph)
    chunks_path = Path(args.chunks)

    if queries_path.exists() and graph_path.exists() and chunks_path.exists():
        run_real(queries_path, graph_path, chunks_path, Path(args.embeddings), out_path, args.k)
        return

    if queries_path.exists() and chunks_path.exists() and not graph_path.exists():
        raise FileNotFoundError(
            f"Missing {graph_path}. Export the instance graph from Neo4j first "
            "(see data/processed/SCHEMA.md)."
        )

    raise SystemExit(f"Missing queries, instance graph, or chunks. Refusing to write a simulated run to {out_path}.")


if __name__ == "__main__":
    main()
