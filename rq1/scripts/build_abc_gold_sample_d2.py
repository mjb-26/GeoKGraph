"""Create a stratified annotation sample for D2."""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import data_path, ensure_dir, read_jsonl, write_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", default=str(data_path("processed", "chunks_D2.jsonl")))
    parser.add_argument("--channel-a", default="results/runs/abc_channel_a.jsonl")
    parser.add_argument("--channel-b", default="results/runs/abc_channel_b.jsonl")
    parser.add_argument("--out", default=str(data_path("gold", "abc_sample_D2.jsonl")))
    parser.add_argument("--num", type=int, default=120, help="Sample size (pilot 120; paper 600+)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    chunks = read_jsonl(args.chunks)

    tag_count: dict[str, int] = defaultdict(int)
    for path in (args.channel_a, args.channel_b):
        p = Path(path)
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            rec = json.loads(line)
            tag_count[rec["chunk_id"]] += len(rec.get("concepts", []))

    def freq_bin(n: int) -> str:
        if n == 0:
            return "none"
        if n <= 2:
            return "low"
        if n <= 5:
            return "mid"
        return "high"

    strata: dict[tuple, list] = defaultdict(list)
    for c in chunks:
        key = (
            c.get("language", "en"),
            bool(c.get("figure_derived")),
            freq_bin(tag_count.get(c["chunk_id"], 0)),
        )
        strata[key].append(c)

    rng = random.Random(args.seed)
    total = len(chunks)
    alloc = {k: max(1, round(args.num * len(v) / total)) for k, v in strata.items()}
    diff = args.num - sum(alloc.values())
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
                "domain": "D2",
                "language": c.get("language"),
                "figure_derived": c.get("figure_derived"),
                "section": c.get("section"),
                "source": c.get("source"),
                "text": c.get("text"),
                "gold_concepts": [],
                "annotator_1": [],
                "annotator_2": [],
                "adjudicated": [],
            }
        )

    ensure_dir(Path(args.out).parent)
    write_jsonl(args.out, out)

    lang = Counter(c["language"] for c in out)
    fig = Counter(c["figure_derived"] for c in out)
    fb = Counter(freq_bin(tag_count.get(c["chunk_id"], 0)) for c in out)
    print(f"Wrote {len(out)} sampled chunks -> {args.out}")
    print("language:", dict(lang), "| figure_derived:", dict(fig), "| freq_bin:", dict(fb))


if __name__ == "__main__":
    main()
