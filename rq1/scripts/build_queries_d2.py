"""Sample D2 ontology labels by depth and language."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import data_path, ensure_dir, write_jsonl  # noqa: E402

HAN_RE = re.compile(r"[一-鿿]")
GLOSS_RE = re.compile(r"[（(]([^（）()]*[A-Za-z][^（）()]*)[)）]")


def extract_en_gloss(label: str) -> str | None:
    """Return a usable English gloss from a bilingual label, else None."""
    m = GLOSS_RE.search(label or "")
    if not m:
        return None
    g = m.group(1).strip().rstrip("​")
    if len(g) <= 3:
        return None
    if not re.search(r"[a-z]", g):
        return None
    return g


def strip_gloss(label: str) -> str:
    """Return the Chinese part of a label with any parenthetical gloss removed."""
    return GLOSS_RE.sub("", label or "").strip().rstrip("​")


def stratified_sample(concepts, num: int, rng, key=None) -> list:
    """Depth-stratified sample of `num` concepts from a list."""
    by_depth: dict[int, list] = defaultdict(list)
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
        out.extend(rng.sample(by_depth[d], min(per_depth[d], len(by_depth[d]))))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", default=str(data_path("processed", "ontology_D2.json")))
    parser.add_argument("--out", default=str(data_path("gold", "queries_D2.jsonl")))
    parser.add_argument("--num", type=int, default=100, help="Number of queries to sample")
    parser.add_argument("--en-frac", type=float, default=0.5, help="Target English fraction (real gloss terms)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    onto = json.loads(Path(args.ontology).read_text(encoding="utf-8"))
    concepts = [c for c in onto["concepts"] if c.get("label")]
    if not concepts:
        raise SystemExit("No concepts with labels found.")

    rng = random.Random(args.seed)

    en_pool = []
    for c in concepts:
        gloss = extract_en_gloss(c["label"])
        if gloss:
            en_pool.append((c, gloss))

    zh_pool = []
    for c in concepts:
        zh = strip_gloss(c["label"])
        if zh and HAN_RE.search(zh):
            zh_pool.append((c, zh))

    n_en = min(round(args.num * args.en_frac), len(en_pool))
    n_zh = args.num - n_en

    en_sel = stratified_sample([c for c, _ in en_pool], n_en, rng)
    en_gloss = {id(c): g for c, g in en_pool}
    zh_sel = stratified_sample([c for c, _ in zh_pool], n_zh, rng)
    zh_text = {id(c): t for c, t in zh_pool}

    selected = [(c, "en", en_gloss[id(c)]) for c in en_sel] + [
        (c, "zh", zh_text[id(c)]) for c in zh_sel
    ]

    selected.sort(key=lambda x: x[0]["id"])
    queries = []
    for i, (c, lang, qtext) in enumerate(selected, start=1):
        queries.append(
            {
                "query_id": f"D2-Q{i:04d}",
                "domain": "D2",
                "concept_id": c["id"],
                "concept_label": c["label"],
                "query_text": qtext,
                "depth": c.get("depth"),
                "lang": lang,
            }
        )

    ensure_dir(Path(args.out).parent)
    write_jsonl(args.out, queries)

    dd = Counter(q["depth"] for q in queries)
    ll = Counter(q["lang"] for q in queries)
    print(f"Wrote {len(queries)} queries -> {args.out}")
    print("language mix:", dict(ll))
    print("depth distribution:", dict(sorted(dd.items(), key=lambda x: (x[0] is None, x[0]))))


if __name__ == "__main__":
    main()
