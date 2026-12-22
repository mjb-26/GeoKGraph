"""Create an immutable experiment snapshot manifest for RQ5."""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

from scripts.utils import (
    ablation_config,
    config_hash,
    global_config,
    result_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return None


def git_status() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "not a git repository"


def main() -> None:
    cfg = global_config()

    snapshot = {
        "project": cfg["project"],
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "git_status": git_status(),
        "config_hashes": {
            "global": config_hash(cfg),
            "component_ablation": config_hash(ablation_config("component_ablation")),
            "cascade": config_hash(ablation_config("cascade")),
        },
        "data_versions": {
            "corpus_version": "real-corpus-v1",
            "corpus_root": cfg.get("corpus", {}).get("root", "../data"),
            "chunk_governance_version": "boundary-aware-v1",
            "ontology_version": "rq2-geokgraph-full + rq2-llm-only ablation",
            "instance_graph_version": "rq3-geokgraph-full + rq3-unconstrained ablation",
            "universal_triples_version": "rq4-universal-triples",
        },
        "dependencies": "requirements.txt",
        "domains": ["D1", "D2", "D3"],
        "no_d4": True,
        "d2_ms_graphrag": "closed",
    }

    out_path = result_path("manifest", "snapshot.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)
    print(f"Snapshot written to {out_path}")


if __name__ == "__main__":
    main()
