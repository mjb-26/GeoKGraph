"""Retrieve passages using the ontology-guided baseline."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from scripts.abc_channel_a import lexical_tag, load_dictionary
from scripts.utils import REPO_ROOT, read_jsonl, result_path

TagMap = Dict[str, List[Tuple[str, float]]]


def load_ontology(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ontology_neighbors(onto: dict) -> Dict[str, Set[str]]:
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for rel in onto.get("relations", []):
        adjacency[rel["source"]].add(rel["target"])
        adjacency[rel["target"]].add(rel["source"])
    return adjacency


def load_channel_tags(path: Path) -> TagMap:
    tags: TagMap = defaultdict(list)
    for rec in read_jsonl(path):
        cid = rec.get("chunk_id")
        if not cid:
            continue
        scored = rec.get("scored_concepts") or [
            {"concept_id": c, "confidence": 1.0} for c in rec.get("concepts", [])
        ]
        for item in scored:
            concept_id = item.get("concept_id")
            if concept_id:
                tags[cid].append((concept_id, float(item.get("confidence", 1.0))))
    return tags


def merge_tag_maps(*maps: TagMap) -> TagMap:
    """Union of channels; keep max confidence per (chunk, concept)."""
    merged: Dict[str, Dict[str, float]] = defaultdict(dict)
    for mapping in maps:
        for chunk_id, pairs in mapping.items():
            for concept_id, conf in pairs:
                prev = merged[chunk_id].get(concept_id)
                if prev is None or conf > prev:
                    merged[chunk_id][concept_id] = conf
    return {cid: list(pairs.items()) for cid, pairs in merged.items()}


def invert_tags(tags: TagMap) -> Dict[str, List[Tuple[str, float]]]:
    """concept_id -> [(chunk_id, confidence)]."""
    inverted: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for chunk_id, pairs in tags.items():
        for concept_id, conf in pairs:
            inverted[concept_id].append((chunk_id, conf))
    return inverted


def lexical_tag_all(chunks: List[dict], ontology_path: Path) -> TagMap:
    dictionary = load_dictionary(ontology_path)
    tags: TagMap = {}
    for chunk in chunks:
        scored = lexical_tag(chunk.get("text", ""), dictionary)
        tags[chunk["chunk_id"]] = [(s["concept_id"], float(s["confidence"])) for s in scored]
    return tags


def load_hybrid_ranks(path: Path) -> Dict[str, List[str]]:
    ranks: Dict[str, List[str]] = defaultdict(list)
    for rec in read_jsonl(path):
        ranks[rec["query_id"]].append(rec["chunk_id"])
    return ranks


def run_hybrid_inprocess(
    queries_path: Path,
    chunks_path: Path,
    embeddings_path: Path,
    k: int,
) -> Dict[str, List[str]]:
    if not embeddings_path.exists():
        print("WARNING: OG-RAG hybrid back-fill skipped (embeddings missing).")
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        hybrid_out = Path(tmp) / "hybrid.jsonl"
        subprocess.check_call(
            [
                sys.executable, "scripts/retrieval_hybrid.py",
                "--queries", str(queries_path),
                "--index", str(chunks_path),
                "--embeddings", str(embeddings_path),
                "--output", str(hybrid_out),
                "--k", str(k),
            ],
            cwd=REPO_ROOT,
        )
        return load_hybrid_ranks(hybrid_out)


def run_real(
    queries_path: Path,
    ontology_path: Path,
    chunks_path: Path,
    output: Path,
    k: int,
    channel_a_path: Path,
    channel_b_path: Path,
    hybrid_run_path: Path,
    embeddings_path: Path,
) -> None:
    onto = load_ontology(ontology_path)
    adjacency = ontology_neighbors(onto)
    queries = read_jsonl(queries_path)
    chunks = read_jsonl(chunks_path)
    if not queries or not chunks:
        raise ValueError("Queries or chunks are empty.")

    chunk_domain: Dict[str, str] = {c["chunk_id"]: c.get("domain", "") for c in chunks}

    tag_maps: List[TagMap] = []
    if channel_a_path.exists():
        tag_maps.append(load_channel_tags(channel_a_path))
    else:
        print(f"WARNING: {channel_a_path} missing; computing Channel A in-process.")
        tag_maps.append(lexical_tag_all(chunks, ontology_path))
    if channel_b_path.exists():
        tag_maps.append(load_channel_tags(channel_b_path))
    else:
        print(
            f"WARNING: {channel_b_path} missing; OG-RAG will use Channel A only. "
            "Run abc_channel_b.py first for A ∪ B grounding."
        )

    concept_to_chunks = invert_tags(merge_tag_maps(*tag_maps))

    if hybrid_run_path.exists():
        hybrid_ranks = load_hybrid_ranks(hybrid_run_path)
    else:
        print(f"WARNING: {hybrid_run_path} missing; running Hybrid in-process for back-fill.")
        hybrid_ranks = run_hybrid_inprocess(queries_path, chunks_path, embeddings_path, k)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for q in queries:
            qid = q["query_id"]
            concept_id = q.get("concept_id", "")
            domain = q.get("domain")

            best: Dict[str, float] = {}
            for cid, conf in concept_to_chunks.get(concept_id, []):
                best[cid] = max(best.get(cid, 0.0), conf)
            for neighbor in adjacency.get(concept_id, set()):
                for cid, conf in concept_to_chunks.get(neighbor, []):
                    best[cid] = max(best.get(cid, 0.0), 0.6 * conf)

            ranked = sorted(best.items(), key=lambda x: (-x[1], x[0]))
            ranked_ids = [cid for cid, _ in ranked]
            if domain:
                in_domain = [c for c in ranked_ids if chunk_domain.get(c) == domain]
                if in_domain:
                    ranked_ids = in_domain

            if len(ranked_ids) < k:
                seen = set(ranked_ids)
                for cid in hybrid_ranks.get(qid, []):
                    if cid not in seen:
                        ranked_ids.append(cid)
                        seen.add(cid)
                    if len(ranked_ids) >= k:
                        break

            for rank, cid in enumerate(ranked_ids[:k], start=1):
                f.write(
                    json.dumps(
                        {"query_id": qid, "chunk_id": cid, "rank": rank, "method": "OGRAG"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"OG-RAG baseline run written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OG-RAG ontology-grounded retrieval baseline.")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--ontology", default="data/processed/ontology.json")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--channel-a", default="results/runs/abc_channel_a.jsonl")
    parser.add_argument("--channel-b", default="results/runs/abc_channel_b.jsonl")
    parser.add_argument("--hybrid-run", default="results/runs/run_hybrid.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings.parquet")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "run_ograg.jsonl")
    queries_path = Path(args.queries)
    ontology_path = Path(args.ontology)
    chunks_path = Path(args.chunks)

    if queries_path.exists() and ontology_path.exists() and chunks_path.exists():
        run_real(
            queries_path,
            ontology_path,
            chunks_path,
            out_path,
            args.k,
            Path(args.channel_a),
            Path(args.channel_b),
            Path(args.hybrid_run),
            Path(args.embeddings),
        )
        return

    raise SystemExit(f"Missing queries, ontology, or chunks. Refusing to write a simulated run to {out_path}.")


if __name__ == "__main__":
    main()
