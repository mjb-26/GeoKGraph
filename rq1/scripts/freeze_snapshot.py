"""Freeze hashes of the RQ1 processed packs, gold, runs, and configs."""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
from pathlib import Path

from scripts.utils import config_hash, global_config, result_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip()
    except Exception:
        return None


def git_status() -> str:
    try:
        return subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT).decode().strip()
    except Exception:
        return "not a git repository"


def collect_paths() -> list[Path]:
    paths = [
        REPO_ROOT / "configs/global.yaml",
    ]
    for d in ["D1", "D2", "D3"]:
        proc = REPO_ROOT / "data" / "processed" / f"{d.lower()}_processed"
        gold = REPO_ROOT / "data" / "gold" / f"{d.lower()}_gold"
        run = REPO_ROOT / "results" / "runs" / d
        paths += [
            proc / f"chunks_{d}.jsonl",
            proc / f"documents_{d}.jsonl",
            proc / f"ontology_{d}.json",
            proc / f"instance_graph_{d}.json",
            gold / f"queries_{d}_eval.jsonl",
            gold / f"retrieval_{d}_silver.jsonl",
            gold / f"retrieval_{d}_onto_silver.jsonl",
            gold / f"abc_sample_{d}.jsonl",
            gold / f"abc_{d}_llm_adj.jsonl",
            run / "run_bm25.jsonl",
            run / "run_dense.jsonl",
            run / "run_hybrid.jsonl",
            run / "run_hybrid_rerank.jsonl",
            run / "run_ograg.jsonl",
            run / "run_geokgraph.jsonl",
            run / "abc_lexical_only.jsonl",
            run / "abc_no_abc.jsonl",
            run / "abc_full.jsonl",
            run / "abc_zeroshot_sample.jsonl",
        ]
        paths.append(proc / f"embeddings_{d}.parquet")
    return paths


def main() -> None:
    cfg = global_config()
    files = {}
    missing = []
    for p in collect_paths():
        rel = str(p.relative_to(REPO_ROOT))
        digest = sha256_file(p)
        if digest is None:
            missing.append(rel)
        else:
            files[rel] = {"sha256": digest, "bytes": p.stat().st_size}
    snapshot = {
        "project": cfg["project"],
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "git_status": git_status(),
        "config_hashes": {
            "global": config_hash(cfg),
        },
        "data_versions": {
            "corpus_version": "rq1-d1-d2-d3-2026-08-27",
            "chunk_governance_version": "frozen-no-rechunk",
            "embedding_version": cfg["retrieval"]["embedding_model"],
            "embedding_dim": cfg["retrieval"]["embedding_dim"],
            "reranker": cfg["retrieval"].get("reranker_model"),
        },
        "files": files,
        "missing": missing,
        "reference_labels": {"retrieval": "silver mentions", "abc": "dual-LLM adjudication"},
    }
    out_path = result_path("manifest", "snapshot.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)
    print("wrote", out_path)
    print("hashed", len(files), "missing", len(missing))


if __name__ == "__main__":
    main()
