"""Create an immutable experiment snapshot manifest."""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

from scripts.utils import config_hash, global_config, load_config, result_path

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
            "baselines": config_hash(load_config("baselines")),
        },
        "data_versions": {
            "corpus_version": "real-v1.0.0",
            "chunk_governance_version": "boundary-aware-v1",
            "embedding_version": cfg["retrieval"]["embedding_model"],
            "embedding_dim": cfg["retrieval"]["embedding_dim"],
        },
        "dependencies": "requirements.txt",
        "domains": list((cfg.get("domains") or {}).keys()),
        "main_table": [
            k for k, spec in cfg.get("instance_methods", {}).items()
            if spec.get("in_main_table", True)
        ],
    }

    out_path = result_path("manifest", "snapshot.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, ensure_ascii=False)
    print(f"Snapshot written to {out_path}")


if __name__ == "__main__":
    main()
