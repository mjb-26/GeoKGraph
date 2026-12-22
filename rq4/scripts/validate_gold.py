#!/usr/bin/env python3
"""Check a gold JSONL against the Phase 3 schema and RQ1 chunk ids."""
from __future__ import annotations

import argparse
import json
from collections import Counter

from scripts.domain_paths import chunks_path, require_domain

REQUIRED = (
    "question_id",
    "domain",
    "question_type",
    "language",
    "question",
    "gold_answer",
    "atomic_claims",
    "required_evidence_chunks",
    "target_entities",
    "minimum_reasoning_depth",
    "unanswerable",
    "annotation",
)
TYPES = {"factual", "multi_hop", "comparative", "synthesis"}
TEMPLATES = (
    "what entity-",
    "how does a relate to b through",
    "using the knowledge graph",
    "according to the triples",
    "cite the chunks",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--domain", required=True)
    args = ap.parse_args()
    domain = require_domain(args.domain)

    chunk_ids = set()
    with chunks_path(domain).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunk_ids.add(json.loads(line)["chunk_id"])

    rows = [json.loads(l) for l in open(args.gold, encoding="utf-8") if l.strip()]
    errors = []
    types = Counter()
    for i, r in enumerate(rows, 1):
        qid = r.get("question_id", f"line-{i}")
        for k in REQUIRED:
            if k not in r:
                errors.append(f"{qid}: missing {k}")
        if r.get("domain") != domain:
            errors.append(f"{qid}: domain {r.get('domain')!r} != {domain}")
        qt = r.get("question_type")
        types[qt] += 1
        if qt not in TYPES:
            errors.append(f"{qid}: bad question_type {qt!r}")
        claims = r.get("atomic_claims") or []
        ev = r.get("required_evidence_chunks") or []
        ents = r.get("target_entities") or []
        if not (3 <= len(claims) <= 6):
            errors.append(f"{qid}: atomic_claims count {len(claims)} (want 3–6)")
        if not (2 <= len(ev) <= 6):
            errors.append(f"{qid}: evidence count {len(ev)} (want 2–6)")
        for cid in ev:
            if cid not in chunk_ids:
                errors.append(f"{qid}: unknown chunk {cid}")
        q = (r.get("question") or "").lower()
        if any(t in q for t in TEMPLATES):
            errors.append(f"{qid}: template / leakage phrasing")
        if qt == "comparative" and len(ents) < 2:
            errors.append(f"{qid}: comparative needs ≥2 target_entities")
        depth = r.get("minimum_reasoning_depth", 0)
        if qt == "factual" and depth != 1:
            errors.append(f"{qid}: factual depth should be 1")
        if qt != "factual" and depth < 2:
            errors.append(f"{qid}: {qt} depth should be ≥2")

    print(f"{args.gold}: {len(rows)} items  types={dict(types)}")
    if errors:
        print(f"{len(errors)} issues:")
        for e in errors:
            print(" ", e)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
