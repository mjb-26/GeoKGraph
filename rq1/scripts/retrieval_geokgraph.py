"""GeoKGraph (full) retrieval: ontology-first gate + shared cross-encoder."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from scripts.rerank_cross_encoder import load_reranker, rerank_candidates
from scripts.utils import REPO_ROOT, global_config, read_jsonl, result_path

MIN_KEEP = 10


def load_ontology(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def expand_concept(concept_id: str, onto: dict, hops: int = 1) -> Set[str]:
    labels = set()
    concepts = {c["id"]: c for c in onto.get("concepts", [])}
    if concept_id in concepts:
        c = concepts[concept_id]
        labels.add(c.get("label", concept_id))
        for alias in c.get("aliases", []):
            labels.add(alias)

    neighbors = set()
    for rel in onto.get("relations", []):
        if rel.get("source") == concept_id:
            neighbors.add(rel.get("target"))
        if rel.get("target") == concept_id:
            neighbors.add(rel.get("source"))
    if hops >= 1:
        for nid in neighbors:
            if nid in concepts:
                labels.add(concepts[nid].get("label", nid))
                for alias in concepts[nid].get("aliases", []):
                    labels.add(alias)
    labels.add(concept_id)
    return {x for x in labels if x}


def soft_rerank(
    candidates: List[str],
    chunks: Dict[str, dict],
    expanded_labels: Set[str],
    abc_tags: Dict[str, Set[str]],
    concept_id: str,
) -> List[str]:
    """Soft refinement: prefers chunks tagged with the concept or containing labels."""
    scored = []
    labels_l = {x.lower() for x in expanded_labels}
    for rank, cid in enumerate(candidates):
        base = 1.0 / (60 + rank + 1)
        text = (chunks.get(cid, {}).get("text") or "").lower()
        lexical_hits = sum(1 for lab in labels_l if lab and lab in text)
        tag_bonus = 0.0
        tags = abc_tags.get(cid, set())
        if concept_id in tags:
            tag_bonus += 0.35
        tag_bonus += 0.05 * len(tags & expanded_labels)
        scored.append((cid, base + 0.08 * lexical_hits + tag_bonus))
    scored.sort(key=lambda x: -x[1])
    return [cid for cid, _ in scored]


def is_supported(
    chunk_id: str,
    chunks: Dict[str, dict],
    expanded_labels: Set[str],
    abc_tags: Dict[str, Set[str]],
    concept_id: str,
) -> bool:
    tags = abc_tags.get(chunk_id, set())
    if concept_id in tags:
        return True
    if tags & expanded_labels:
        return True
    text = (chunks.get(chunk_id, {}).get("text") or "").lower()
    return any(lab.lower() in text for lab in expanded_labels if lab)


def select_for_rerank(
    ranked: List[str],
    chunks: Dict[str, dict],
    expanded_labels: Set[str],
    abc_tags: Dict[str, Set[str]],
    concept_id: str,
    min_keep: int,
    max_keep: int,
) -> List[str]:
    supported = [
        cid
        for cid in ranked
        if is_supported(cid, chunks, expanded_labels, abc_tags, concept_id)
    ]
    rest = [cid for cid in ranked if cid not in set(supported)]
    if len(supported) >= min_keep:
        return supported[:max_keep]
    return (supported + rest)[: max(min_keep, min(len(ranked), max_keep))]


def load_abc_tags(abc_path: Path | None = None) -> Dict[str, Set[str]]:
    abc_tags: Dict[str, Set[str]] = {}
    candidates = []
    if abc_path is not None:
        candidates.append(Path(abc_path))
    candidates.extend(
        [
            Path("results/runs/abc_full.jsonl"),
            Path("results/runs/abc_no_abc.jsonl"),
            Path("data/processed/chunk_abc_tags.jsonl"),
        ]
    )
    for cand in candidates:
        if cand.exists():
            for rec in read_jsonl(cand):
                abc_tags[rec["chunk_id"]] = set(rec.get("concepts", []))
            break
    if not abc_tags:
        merged: Dict[str, Set[str]] = defaultdict(set)
        for cand in [
            Path("results/runs/abc_channel_a.jsonl"),
            Path("results/runs/abc_channel_b.jsonl"),
        ]:
            if not cand.exists():
                continue
            for rec in read_jsonl(cand):
                merged[rec["chunk_id"]].update(rec.get("concepts", []))
        abc_tags = dict(merged)
    return abc_tags


def run_real(
    queries_path: Path,
    ontology_path: Path,
    chunks_path: Path,
    embeddings_path: Path,
    output: Path,
    k: int,
    rerank_depth: int,
    require_reranker: bool,
    abc_path: Path | None = None,
) -> None:
    cfg = global_config()
    model_name = cfg["retrieval"].get("reranker_model", "BAAI/bge-reranker-v2-m3")
    onto = load_ontology(ontology_path)
    queries = read_jsonl(queries_path)
    chunks = {c["chunk_id"]: c for c in read_jsonl(chunks_path)}
    text_by_id = {cid: rec.get("text", "") for cid, rec in chunks.items()}
    abc_tags = load_abc_tags(abc_path)

    with tempfile.TemporaryDirectory() as tmp:
        exp_queries = Path(tmp) / "expanded_queries.jsonl"
        with open(exp_queries, "w", encoding="utf-8") as f:
            for q in queries:
                labels = expand_concept(q.get("concept_id", ""), onto)
                rec = dict(q)
                rec["query_text"] = " ".join(sorted(labels))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        hybrid_out = Path(tmp) / "hybrid.jsonl"
        cmd = [
            sys.executable, "scripts/retrieval_hybrid.py",
            "--queries", str(exp_queries),
            "--index", str(chunks_path),
            "--embeddings", str(embeddings_path),
            "--output", str(hybrid_out),
            "--k", str(max(k, rerank_depth)),
        ]
        subprocess.check_call(cmd, cwd=REPO_ROOT)

        candidates: Dict[str, List[str]] = defaultdict(list)
        with open(hybrid_out, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                candidates[rec["query_id"]].append(rec["chunk_id"])

    reranker = load_reranker(model_name, require=require_reranker)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for q in queries:
            qid = q["query_id"]
            concept_id = q.get("concept_id", "")
            labels = expand_concept(concept_id, onto)
            ranked = soft_rerank(
                candidates.get(qid, []),
                chunks,
                labels,
                abc_tags,
                concept_id,
            )
            gated = select_for_rerank(
                ranked,
                chunks,
                labels,
                abc_tags,
                concept_id,
                min_keep=MIN_KEEP,
                max_keep=rerank_depth,
            )
            qtext = q.get("query_text") or q.get("concept_label") or concept_id
            reranked = rerank_candidates(qtext, gated, text_by_id, rerank_depth, reranker)
            for rank, cid in enumerate(reranked[:k], start=1):
                f.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "chunk_id": cid,
                            "rank": rank,
                            "method": "GeoKGraph",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"GeoKGraph run written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoKGraph retrieval.")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--ontology", default="data/processed/ontology.json")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings.parquet")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rerank-depth", type=int, default=None)
    parser.add_argument(
        "--require-reranker",
        action="store_true",
        help="Fail if FlagEmbedding / the reranker checkpoint cannot be loaded.",
    )
    parser.add_argument(
        "--abc-full",
        default=None,
        help="Full ABC JSONL for the ontology/ABC gate (per-domain file).",
    )
    args = parser.parse_args()

    cfg = global_config()
    rerank_depth = args.rerank_depth or cfg["retrieval"].get("rerank_depth", 50)
    out_path = Path(args.output) if args.output else result_path("runs", "run_geokgraph.jsonl")
    queries_path = Path(args.queries)
    ontology_path = Path(args.ontology)
    chunks_path = Path(args.chunks)

    if queries_path.exists() and ontology_path.exists() and chunks_path.exists():
        run_real(
            queries_path,
            ontology_path,
            chunks_path,
            Path(args.embeddings),
            out_path,
            args.k,
            rerank_depth,
            args.require_reranker,
            Path(args.abc_full) if args.abc_full else None,
        )
        return

    raise SystemExit(f"Missing queries, ontology, or chunks. Refusing to write a simulated run to {out_path}.")


if __name__ == "__main__":
    main()
