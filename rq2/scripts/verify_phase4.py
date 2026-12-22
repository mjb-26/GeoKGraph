"""Phase 4 gate: full method filters the same pool without a second LLM call."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.domain_paths import artifact_path
from scripts.utils import REPO_ROOT, read_jsonl


def main() -> int:
    domain = "D1"
    src = artifact_path(domain, "_phase4_pool.jsonl")
    src.parent.mkdir(parents=True, exist_ok=True)
    pool = [
        {
            "artifact_id": "ONT-D1-TEST-0001",
            "domain": domain,
            "method": "Corpus_grounded_no_constraints",
            "artifact_type": "concept",
            "label_en": "Tmax",
            "label_zh": "Tmax",
            "parent_concept": "optical parameter",
            "source": None,
            "target": None,
            "relation_type": None,
            "statement": None,
            "support_chunks": ["D1-DOC0001-CH0001"],
            "expert_accept": None,
            "redundant_with": None,
            "hierarchy_valid": None,
        },
        {
            "artifact_id": "ONT-D1-TEST-0002",
            "domain": domain,
            "method": "Corpus_grounded_no_constraints",
            "artifact_type": "concept",
            "label_en": "phase4 novel test concept",
            "label_zh": "阶段四新概念",
            "parent_concept": "烃源岩",
            "source": None,
            "target": None,
            "relation_type": None,
            "statement": None,
            "support_chunks": ["D1-DOC0001-CH0001"],
            "expert_accept": None,
            "redundant_with": None,
            "hierarchy_valid": None,
        },
        {
            "artifact_id": "ONT-D1-TEST-0003",
            "domain": domain,
            "method": "Corpus_grounded_no_constraints",
            "artifact_type": "concept",
            "label_en": "self parented",
            "label_zh": "自指",
            "parent_concept": "自指",
            "source": None,
            "target": None,
            "relation_type": None,
            "statement": None,
            "support_chunks": ["D1-DOC0001-CH0001"],
            "expert_accept": None,
            "redundant_with": None,
            "hierarchy_valid": None,
        },
    ]
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool), encoding="utf-8")

    dest = artifact_path(domain, "ontology_geokgraph_full.jsonl")
    if dest.exists():
        dest.unlink()

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/ontology_expand_geokgraph.py",
            "--domain",
            domain,
            "--from-artifacts",
            str(src),
        ],
        cwd=REPO_ROOT,
        env={**{k: v for k, v in __import__("os").environ.items()}, "PYTHONPATH": "."},
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        print("PHASE 4 FAIL: geokgraph wrapper exited non-zero")
        return 1

    kept = read_jsonl(dest)
    labels = {(a.get("label_en") or "") for a in kept}
    errors = []
    if any(a["method"] != "GeoKGraph_full" for a in kept):
        errors.append("output method not rewritten to GeoKGraph_full")
    if "Tmax" in labels:
        errors.append("seed-redundant Tmax was not dropped")
    if "self parented" in labels:
        errors.append("self-parented concept was not dropped")
    if "phase4 novel test concept" not in labels:
        errors.append("valid novel concept was not kept")
    if "LLM_API_KEY" in (proc.stderr + proc.stdout) and "chat" in proc.stderr:
        errors.append("wrapper appears to have called the LLM")

    dest.unlink(missing_ok=True)
    src.unlink(missing_ok=True)

    if errors:
        print("PHASE 4 FAIL")
        for err in errors:
            print(f"  - {err}")
        print(proc.stdout)
        return 1
    print(proc.stdout)
    print("PHASE 4 PASS: Valid() filters the same pool; no second LLM pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
