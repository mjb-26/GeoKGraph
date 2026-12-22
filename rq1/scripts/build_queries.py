"""Build depth-stratified retrieval queries for a domain from its exported ontology."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import domain_gold_dir, domain_processed_dir, ensure_dir, write_jsonl  # noqa: E402

HAN_RE = re.compile(r"[一-鿿]")
LATIN_RE = re.compile(r"[A-Za-z]")
GLOSS_RE = re.compile(r"[（(]([^（）()]*[A-Za-z][^（）()]*)[)）]")


def detect_language(text: str) -> str:
    han = len(HAN_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    total = han + latin
    if total == 0:
        return "en"
    if han > 0 and latin > 0 and (han / total > 0.15) and (latin / total > 0.15):
        return "mixed"
    return "zh" if han / total >= 0.3 else "en"


def stratified_sample(concepts: list[dict], num: int, rng: random.Random) -> list[dict]:
    """Depth-stratified sample of `num` concepts from a list."""
    by_depth: dict[int, list[dict]] = defaultdict(list)
    for c in concepts:
        d = c.get("depth")
        by_depth[d if d is not None else -1].append(c)

    depths = sorted(by_depth)
    total = len(concepts)
    if num >= total:
        return list(concepts)

    per_depth = {d: max(1, round(num * len(by_depth[d]) / total)) for d in depths}
    diff = num - sum(per_depth.values())
    order = sorted(depths, key=lambda d: -len(by_depth[d]))
    i = 0
    while diff != 0 and order:
        d = order[i % len(order)]
        if diff > 0:
            per_depth[d] += 1
            diff -= 1
        elif per_depth[d] > 1:
            per_depth[d] -= 1
            diff += 1
        i += 1

    out = []
    for d in depths:
        pool = by_depth[d]
        k = min(per_depth[d], len(pool))
        out.extend(rng.sample(pool, k))
    return out


def build_queries(domain: str, num: int = 100, seed: int = 42) -> list[dict]:
    domain = domain.upper()
    p_dir = domain_processed_dir(domain)
    g_dir = domain_gold_dir(domain)

    onto_path = p_dir / f"ontology_{domain}.json"
    if not onto_path.exists():
        raise SystemExit(f"Ontology file not found: {onto_path}")

    onto = json.loads(onto_path.read_text(encoding="utf-8"))
    concepts = [c for c in onto.get("concepts", []) if c.get("label")]
    if not concepts:
        raise SystemExit("No concepts with labels found.")

    rng = random.Random(seed)
    sampled = stratified_sample(concepts, min(num, len(concepts)), rng)
    rng.shuffle(sampled)

    queries = []
    for i, c in enumerate(sampled, start=1):
        label = c["label"].strip()
        lang = detect_language(label)
        qid = f"{domain}-Q{i:04d}"
        queries.append(
            {
                "query_id": qid,
                "domain": domain,
                "concept_id": c["id"],
                "concept_label": label,
                "query_text": label,
                "depth": c.get("depth"),
                "lang": lang,
            }
        )

    out_100 = g_dir / f"queries_{domain}_100.jsonl"
    out_std = g_dir / f"queries_{domain}.jsonl"
    ensure_dir(g_dir)
    if domain == "D2":
        write_jsonl(str(out_100), queries)
    write_jsonl(str(out_std), queries)

    lang_counts = Counter(q["lang"] for q in queries)
    depth_counts = Counter(q["depth"] for q in queries)
    print(f"=== Domain {domain} Queries Generated ===")
    print(f"Total queries: {len(queries)}")
    print(f"Languages:     {dict(lang_counts)}")
    print(f"Depths:        {dict(sorted(depth_counts.items(), key=lambda x: str(x[0])))}")
    print(f"Wrote:")
    if domain == "D2":
        print(f"  - {out_100}")
    print(f"  - {out_std}")
    return queries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="D1", choices=["D1", "D2", "D3", "d1", "d2", "d3"])
    parser.add_argument("--num", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_queries(args.domain, num=args.num, seed=args.seed)


if __name__ == "__main__":
    main()
