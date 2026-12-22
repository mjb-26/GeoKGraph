#!/usr/bin/env python3
"""Run QA methods on a domain and resume from saved predictions."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.domain_paths import (
    IN_REPO_METHODS,
    prediction_path,
    require_domain,
    set_asset_root,
)
from scripts.llm_helper import load_paper_env
from scripts.qa_common import already_done, load_questions
from scripts.qa_document_rag_real import answer_one as rag_answer
from scripts.qa_geokgraph_real import answer_one as geokgraph_answer
from scripts.qa_llm_only_real import answer_one as llm_only_answer
from scripts.qa_triplerag_real import answer_one as triplerag_answer
from scripts.retrieve import DomainStore, HybridRetriever
from scripts.utils import global_config

ANSWER_FNS = {
    "llm_only": llm_only_answer,
    "rag": rag_answer,
    "triplerag": triplerag_answer,
    "geokgraph": geokgraph_answer,
}

NEEDS_STORE = {"rag", "triplerag", "geokgraph"}
NEEDS_TRIPLES = {"triplerag", "geokgraph"}


def main() -> int:
    ap = argparse.ArgumentParser(description="RQ4 file-based batch runner")
    ap.add_argument("--domain", required=True, help="D1, D2, or D3")
    ap.add_argument("--methods", required=True, help="comma-separated: llm_only,rag,triplerag,geokgraph")
    ap.add_argument("--gold", required=True, help="gold JSONL path")
    ap.add_argument("--tag", default="final", help="output identifier")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--asset-root",
        default="",
        help="Optional condition-local processed root (parent of D1/D2/D3). "
        "Does not write into rq4/data/processed when set.",
    )
    ap.add_argument(
        "--output",
        default="",
        help="Override prediction JSONL path (RQ5 writes under rq5/results).",
    )
    args = ap.parse_args()

    load_paper_env()
    if args.asset_root:
        set_asset_root(args.asset_root)
        print(f"Asset root: {args.asset_root}")
    domain = require_domain(args.domain)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in ANSWER_FNS]
    if unknown:
        raise SystemExit(
            f"Unsupported methods {unknown}. In-repo methods: {list(IN_REPO_METHODS)}. "
            "hipporag / ms_graphrag wait for Phase 6 adapters."
        )
    cfg = global_config()["retrieval"]
    top_k = args.top_k or int(cfg.get("top_k_chunks", 20))

    gold_path = Path(args.gold)
    questions = load_questions(gold_path, domain=domain)
    if not questions:
        questions = load_questions(gold_path)
        for q in questions:
            q.setdefault("domain", domain)
    if args.limit:
        questions = questions[: args.limit]
    print(f"Loaded {len(questions)} questions; domain={domain}; methods={methods}; top_k={top_k}")

    gold_questions = {
        q["question_id"]: q.get("question") or "" for q in questions if q.get("question_id")
    }

    store = None
    retriever = None
    if any(m in NEEDS_STORE for m in methods):
        load_triples = any(m in NEEDS_TRIPLES for m in methods)
        print(f"Loading domain store ({domain}, triples={load_triples})...")
        store = DomainStore.load(
            domain,
            load_triples=load_triples,
            asset_root=args.asset_root or None,
        )
        retriever = HybridRetriever(store)
        print(f"  chunks={len(store.chunk_ids)} triples={len(store.triple_ids)}")

    for method in methods:
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_path = prediction_path(domain, method, args.tag)
        done = already_done(out_path, gold_questions=gold_questions)
        if done:
            print(f"[{method}] resuming — {len(done)} already done")
        fn = ANSWER_FNS[method]
        n_ok = n_err = 0
        with out_path.open("a", encoding="utf-8") as out:
            for q in questions:
                qid = q["question_id"]
                if qid in done:
                    continue
                rec = fn(q, retriever=retriever, top_k=top_k)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                if rec.get("error"):
                    n_err += 1
                    print(f"[{method}] {qid} ERROR {rec['error']}", flush=True)
                else:
                    n_ok += 1
                    nc = len(rec.get("citations") or [])
                    print(f"[{method}] {qid} ok {rec['latency_s']}s cites={nc}", flush=True)
                time.sleep(0.2)
        print(f"[{method}] ok={n_ok} err={n_err} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
