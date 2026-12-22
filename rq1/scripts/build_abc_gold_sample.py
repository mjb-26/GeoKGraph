"""Sample chunks for LLM-assisted annotation."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.build_silver_retrieval import is_dump_section
from scripts.utils import domain_gold_dir, domain_processed_dir, read_jsonl, write_jsonl, ensure_dir


def freq_bin(n: int) -> str:
    if n == 0:
        return "none"
    if n <= 2:
        return "low"
    if n <= 5:
        return "mid"
    return "high"


def load_tag_counts(domain: str) -> dict[str, int]:
    tag_count: dict[str, int] = defaultdict(int)
    for name in ("abc_channel_a.jsonl", "abc_channel_b.jsonl"):
        p = Path("results/runs") / domain / name
        if not p.exists():
            continue
        for rec in read_jsonl(p):
            tag_count[rec["chunk_id"]] += len(rec.get("concepts", []))
    return tag_count


def sample_domain(domain: str, num: int, seed: int) -> list[dict]:
    DX = domain.upper()
    chunks = read_jsonl(domain_processed_dir(DX) / f"chunks_{DX}.jsonl")
    tag_count = load_tag_counts(DX)
    strata: dict[tuple, list] = defaultdict(list)
    for c in chunks:
        key = (
            c.get("language") or "unk",
            "dump" if is_dump_section(c.get("section")) else "body",
            freq_bin(tag_count.get(c["chunk_id"], 0)),
        )
        strata[key].append(c)

    rng = random.Random(seed)
    total = max(len(chunks), 1)
    alloc = {k: max(1, round(num * len(v) / total)) for k, v in strata.items()}
    diff = num - sum(alloc.values())
    order = sorted(strata, key=lambda k: -len(strata[k]))
    i = 0
    while diff != 0 and order:
        k = order[i % len(order)]
        if diff > 0:
            alloc[k] += 1
            diff -= 1
        elif alloc[k] > 1:
            alloc[k] -= 1
            diff += 1
        i += 1

    sample = []
    for k, group in strata.items():
        sample.extend(rng.sample(group, min(alloc[k], len(group))))
    sample.sort(key=lambda c: c["chunk_id"])
    out = []
    for c in sample:
        out.append(
            {
                "chunk_id": c["chunk_id"],
                "domain": DX,
                "language": c.get("language"),
                "figure_derived": c.get("figure_derived"),
                "section": c.get("section"),
                "source": c.get("source"),
                "dump_section": is_dump_section(c.get("section")),
                "text": c.get("text"),
                "gold_concepts": [],
                "annotator_1": [],
                "annotator_2": [],
                "adjudicated": [],
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["D1", "D2", "D3"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--num", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    domains = ["D1", "D2", "D3"] if args.all else [args.domain]
    if not domains or domains[0] is None:
        parser.error("pass --domain DX or --all")
    for d in domains:
        rows = sample_domain(d, args.num, args.seed)
        out = domain_gold_dir(d) / f"abc_sample_{d}.jsonl"
        ensure_dir(out.parent)
        write_jsonl(out, rows)
        lang = Counter(r.get("language") for r in rows)
        dump = Counter(r["dump_section"] for r in rows)
        print(f"[{d}] {len(rows)} -> {out}  lang={dict(lang)} dump={dict(dump)}")


if __name__ == "__main__":
    main()
