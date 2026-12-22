"""Small mechanistic L1→L2→L3 audit on a fixed D1 evidence slice."""
from __future__ import annotations

import json
import random
from pathlib import Path

from scripts.cascade_paths import condition_dir, rq4_processed
from scripts.utils import read_jsonl, result_path


def _overlap_rate(a: str, b: str) -> float:
    ta = set(a.lower().split())
    tb = set(b.lower().split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def main() -> None:
    rng = random.Random(42)
    clean = read_jsonl(rq4_processed() / "D1" / "chunks_D1.jsonl")
    l1_dir = condition_dir("l1_off", "D1")
    if not (l1_dir / "l1_span_map.jsonl").exists():
        print("skip audit: L1 span map missing")
        return
    span = read_jsonl(l1_dir / "l1_span_map.jsonl")
    l1_chunks = {c["chunk_id"]: c for c in read_jsonl(l1_dir / "chunks_D1.jsonl")}
    clean_by_id = {c["chunk_id"]: c for c in clean}

    sample = span[:: max(1, len(span) // 12)][:12]
    rows = []
    for rec in sample:
        deg = l1_chunks.get(rec["degraded_chunk_id"], {})
        best = (rec.get("clean_overlaps") or [{}])[0]
        cid = best.get("clean_chunk_id")
        clean_text = (clean_by_id.get(cid) or {}).get("text", "")
        jacc = _overlap_rate(flatten := (deg.get("text") or ""), clean_text)
        rows.append(
            {
                "degraded_chunk_id": rec["degraded_chunk_id"],
                "clean_chunk_id": cid,
                "token_jaccard": round(jacc, 3),
                "n_clean_overlaps": len(rec.get("clean_overlaps") or []),
            }
        )

    l3 = condition_dir("l3_off", "D1") / "l3_stats.json"
    l3_stats = json.loads(l3.read_text()) if l3.exists() else {}
    report = {
        "n_slice": len(rows),
        "mean_token_jaccard": round(sum(r["token_jaccard"] for r in rows) / len(rows), 3) if rows else None,
        "l1_note": "Jaccard << 1 means the synthetic L1 window+noise moved the text.",
        "l3_stats": l3_stats,
        "rows": rows,
        "not_the_qa_graph": True,
    }
    out = result_path("manifest", "propagation_audit.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Propagation audit -> {out} mean_jaccard={report['mean_token_jaccard']}")


if __name__ == "__main__":
    main()
