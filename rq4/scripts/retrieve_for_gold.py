#!/usr/bin/env python3
"""Corpus-first gold assistant: BM25 + dense over RQ1 chunks. No GeoKGraph."""
from __future__ import annotations

import argparse
import json
import sys

from scripts.domain_paths import require_domain
from scripts.retrieve import DomainStore, HybridRetriever
from scripts.utils import global_config


def main() -> int:
    ap = argparse.ArgumentParser(description="BM25+dense gold-assist retriever")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--question", default="", help="question text")
    ap.add_argument("--jsonl", default="", help="optional JSONL of draft questions")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--snippet", type=int, default=400, help="snippet character cap")
    ap.add_argument(
        "--exclude",
        default="",
        help="comma-separated chunk ids or doc prefixes to drop (e.g. D1-DOC0022-CH0008,D2-DOC0338)",
    )
    ap.add_argument(
        "--fetch-k",
        type=int,
        default=0,
        help="retrieve this many before exclude-filter; default max(top-k*2, top-k+10)",
    )
    args = ap.parse_args()

    domain = require_domain(args.domain)
    k = args.top_k or int(global_config()["retrieval"].get("top_k_chunks", 20))
    print(f"Loading {domain} chunks...", file=sys.stderr)
    store = DomainStore.load(domain, load_triples=False)
    retriever = HybridRetriever(store)

    questions: list[tuple[str, str]] = []
    if args.jsonl:
        from scripts.utils import read_jsonl

        for rec in read_jsonl(args.jsonl):
            questions.append((rec.get("question_id", ""), rec.get("question", "")))
    elif args.question:
        questions.append(("Q", args.question))
    else:
        raise SystemExit("Pass --question or --jsonl")

    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    fetch_k = args.fetch_k or (max(k * 2, k + 10) if exclude else k)

    def _drop(chunk_id: str) -> bool:
        for ex in exclude:
            if chunk_id == ex or chunk_id.startswith(ex):
                return True
        return False

    for qid, qtext in questions:
        hits = retriever.retrieve_chunks(qtext, k=fetch_k)
        kept = [h for h in hits if not _drop(h.item_id)][:k]
        print(f"\n=== {qid} ===")
        print(qtext)
        if exclude:
            n_drop = sum(1 for h in hits if _drop(h.item_id))
            print(f"(dropped {n_drop} excluded hits; showing {len(kept)})", file=sys.stderr)
        for rank, h in enumerate(kept, start=1):
            snip = (h.text or "").replace("\n", " ").strip()
            if len(snip) > args.snippet:
                snip = snip[: args.snippet] + "…"
            rec = {"rank": rank, "chunk_id": h.item_id, "snippet": snip}
            print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
