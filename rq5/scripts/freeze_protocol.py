"""Freeze the D1–D3 RQ5 protocol against the RQ4 finals."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.cascade_paths import (
    DOMAINS,
    file_sha256,
    rq4_gold,
    rq4_processed,
    rq4_results,
    sha16,
)
from scripts.utils import REPO_ROOT, global_config, result_path


def parity_clean() -> dict:
    """Clean RQ5 condition must be the RQ4 processed tree (same files)."""
    root = rq4_processed()
    report = {"ok": True, "domains": {}}
    for domain in DOMAINS:
        ddir = root / domain
        chunks = ddir / f"chunks_{domain}.jsonl"
        onto = ddir / f"ontology_{domain}.json"
        triples = ddir / f"universal_triples_{domain}.jsonl"
        row = {
            "dir": str(ddir),
            "chunks_exists": chunks.exists(),
            "ontology_exists": onto.exists(),
            "triples_exists": triples.exists(),
        }
        if chunks.exists():
            ids = []
            with chunks.open(encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 20:
                        break
                    rec = json.loads(line)
                    ids.append(rec.get("chunk_id"))
            row["first20_chunk_ids"] = ids
            row["chunks_sha16"] = sha16(chunks)
        pred = rq4_results() / f"{domain}_geokgraph_final.jsonl"
        row["rq4_geokgraph_final"] = pred.exists()
        if pred.exists():
            n = sum(1 for line in pred.open(encoding="utf-8") if line.strip())
            row["n_geokgraph_final"] = n
            if n != 40:
                report["ok"] = False
        if not (chunks.exists() and onto.exists() and triples.exists() and pred.exists()):
            report["ok"] = False
        report["domains"][domain] = row
    return report


def asset_hashes() -> dict:
    hashes = {"rq4_processed": {}, "rq4_gold": {}, "rq4_finals": {}}
    for domain in DOMAINS:
        ddir = rq4_processed() / domain
        hashes["rq4_processed"][domain] = {}
        for name in (
            f"chunks_{domain}.jsonl",
            f"ontology_{domain}.json",
            f"universal_triples_{domain}.jsonl",
        ):
            p = ddir / name
            if p.exists():
                hashes["rq4_processed"][domain][name] = sha16(p)
        g = rq4_gold() / f"{domain}.jsonl"
        if g.exists():
            hashes["rq4_gold"][f"{domain}.jsonl"] = sha16(g)
        for method in ("geokgraph", "llm_only"):
            p = rq4_results() / f"{domain}_{method}_final.jsonl"
            if p.exists():
                hashes["rq4_finals"][p.name] = sha16(p)
    return hashes


def main() -> None:
    parity = parity_clean()
    hashes = asset_hashes()
    protocol = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "domains": list(DOMAINS),
        "d2_ms_graphrag": "unavailable (index incomplete)",
        "s1": "rq4 geokgraph final (L4 off)",
        "s2": "rq4 llm_only final",
        "s3": "L4 abstain on S1 + reused RQ1–RQ3 stage gates",
        "parity_clean": parity,
        "asset_hashes": hashes,
        "note": (
            "S1 construction already used governed L1–L3. Only L4 is newly off. "
            "RQ4 source files are read-only inputs."
        ),
    }
    out = result_path("manifest", "protocol_freeze.json")
    out.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Protocol freeze -> {out}")
    print(f"Clean parity ok={parity['ok']}")
    if not parity["ok"]:
        raise SystemExit("Clean parity failed: RQ4 processed/finals incomplete.")


if __name__ == "__main__":
    main()
