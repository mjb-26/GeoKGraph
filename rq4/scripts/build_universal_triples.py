"""Flatten RQ1 instance graphs into universal triples JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.domain_paths import (
    instance_graph_path,
    parse_domains,
    set_asset_root,
    triples_path,
)
from scripts.utils import write_jsonl


def flatten_graph(graph: dict, domain: str) -> list[dict]:
    entities = {e["id"]: e for e in graph.get("entities", []) if e.get("id")}
    seen: set[tuple[str, str, str]] = set()
    records = []
    n = 0
    for rel in graph.get("relations", []):
        src = rel.get("source") or rel.get("head") or ""
        tgt = rel.get("target") or rel.get("tail") or ""
        rtype = rel.get("type") or rel.get("relation") or ""
        if not src or not tgt or not rtype:
            continue
        key = (src, rtype, tgt)
        if key in seen:
            continue
        seen.add(key)
        n += 1
        head_ent = entities.get(src, {})
        tail_ent = entities.get(tgt, {})
        head = head_ent.get("label") or src
        tail = tail_ent.get("label") or tgt
        provenance = (
            rel.get("provenance_chunks")
            or rel.get("source_chunks")
            or rel.get("chunk_ids")
            or []
        )
        records.append(
            {
                "triple_id": f"{domain}-T{n:06d}",
                "head": head,
                "relation": rtype,
                "tail": tail,
                "head_id": src,
                "tail_id": tgt,
                "surface": f"{head} --{rtype}--> {tail}",
                "provenance_chunks": provenance,
                "domain": domain,
            }
        )
    return records


def build_domain(domain: str) -> Path:
    src = instance_graph_path(domain)
    if not src.exists():
        raise FileNotFoundError(
            f"Instance graph missing for {domain}: {src}. Run stage_rq1_assets.py first."
        )
    with open(src, "r", encoding="utf-8") as f:
        graph = json.load(f)
    records = flatten_graph(graph, domain)
    out = triples_path(domain)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, records)
    print(f"  {domain}: {len(records)} triples -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build universal triples from instance graphs")
    parser.add_argument("--domain", default="all", help="D1, D2, D3, or all")
    parser.add_argument("--asset-root", default="", help="Optional condition-local processed root")
    args = parser.parse_args()
    if args.asset_root:
        set_asset_root(args.asset_root)
    for domain in parse_domains(args.domain):
        build_domain(domain)


if __name__ == "__main__":
    main()
