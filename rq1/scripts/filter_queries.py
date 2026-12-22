"""Filter ambiguous queries and stratify the evaluation sample."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import domain_gold_dir, domain_processed_dir  # noqa: E402

MIN_HITS = 3
GENERIC_FRAC = 0.30
TARGET = 50
MAX_KEEP = 60
SEED = 20260826

BLOCKLIST = {
    "s", "c", "n", "o", "k", "p", "t", "u", "v", "z", "e", "w",
    "basin", "period", "fault", "rock", "sand", "shale", "coal",
    "sea", "lake", "river", "layer", "zone", "formation", "member",
    "纪",
}


def normalize_label(label: str) -> list[str]:
    """Split a concept label into surface forms.

    Labels often look like '古新统（Paleocene series）' — split on CJK/latin
    parentheses and keep each non-empty stripped part as a surface form.
    """
    if not label:
        return []
    parts = re.split(r"[（）()]", label)
    forms = []
    for p in parts:
        p = p.strip()
        if p:
            forms.append(p)
    return forms


def surface_forms(query: dict, concept_aliases: list[str]) -> list[str]:
    """All surface forms to search for in the corpus for one query."""
    forms: list[str] = []
    forms += normalize_label(query.get("concept_label", ""))
    qt = (query.get("query_text") or "").strip()
    if qt:
        forms.append(qt)
    forms += [a for a in (concept_aliases or []) if a and a.strip()]
    seen, out = set(), []
    for f in forms:
        f = f.strip()
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def is_junk(query_text: str) -> bool:
    """Pure symbol / single uppercase latin letter."""
    qt = query_text.strip()
    if len(qt) <= 1:
        return True
    if len(qt) <= 2 and qt.isalpha() and qt.isupper():
        return True
    return False


def in_blocklist(query_text: str) -> bool:
    return query_text.strip().lower() in BLOCKLIST


def count_hits(texts: list[str], forms: list[str]) -> tuple[int, set[int]]:
    """Return (n_chunks_matching, set_of_chunk_indices)."""
    cjk_forms = []
    lat_forms = []
    for f in forms:
        if re.search(r"[一-鿿]", f):
            cjk_forms.append(f)
        else:
            lat_forms.append(f)

    lat_patterns = []
    for f in lat_forms:
        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(f.lower()) + r"(?![A-Za-z0-9])")
        lat_patterns.append((f, pat))

    hit_idx: set[int] = set()
    for i, text in enumerate(texts):
        t = text
        matched = False
        for f in cjk_forms:
            if f in t:
                matched = True
                break
        if not matched:
            tl = t.lower()
            for _, pat in lat_patterns:
                if pat.search(tl):
                    matched = True
                    break
        if matched:
            hit_idx.add(i)
    return len(hit_idx), hit_idx


def load_concept_aliases(proc: Path, domain: str) -> dict[str, list[str]]:
    """Return concept_id -> list of alias surface forms (handles both schemas)."""
    cand = sorted(proc.glob(f"concept_dictionary_{domain}*.json"))
    aliases: dict[str, list[str]] = {}
    for f in cand:
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for rec in data:
                cid = rec.get("concept_id")
                if cid:
                    aliases.setdefault(cid, [])
                    aliases[cid] += rec.get("aliases") or []
        elif isinstance(data, dict):
            for cid, vals in data.items():
                aliases.setdefault(cid, [])
                if isinstance(vals, list):
                    aliases[cid] += [v for v in vals if isinstance(v, str)]
                elif isinstance(vals, str):
                    aliases[cid].append(vals)
    return aliases


def stratify(kept: list[dict], target: int) -> list[dict]:
    """Stratify survivors by (depth, lang) to ~target, proportional sampling."""
    rng = random.Random(SEED)
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for q in kept:
        buckets[(q["depth"], q["lang"])].append(q)
    total = sum(len(v) for v in buckets.values())
    if total <= target:
        return kept
    out: list[dict] = []
    for key, items in buckets.items():
        alloc = max(1, round(target * len(items) / total))
        rng.shuffle(items)
        out.extend(items[:alloc])
    if len(out) > target:
        rng.shuffle(out)
        out = out[:target]
    elif len(out) < target:
        chosen_ids = {q["query_id"] for q in out}
        rest = [q for q in kept if q["query_id"] not in chosen_ids]
        rng.shuffle(rest)
        out.extend(rest[: target - len(out)])
    out.sort(key=lambda q: q["query_id"])
    return out


def run(domain: str) -> None:
    gold = domain_gold_dir(domain)
    proc = domain_processed_dir(domain)
    DX = domain.upper()
    src = gold / ("queries_D2_100.jsonl" if DX == "D2" else f"queries_{DX}.jsonl")
    chunks_f = proc / f"chunks_{DX}.jsonl"
    if not src.exists():
        raise FileNotFoundError(src)
    if not chunks_f.exists():
        raise FileNotFoundError(chunks_f)

    queries = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    aliases = load_concept_aliases(proc, DX)

    print(f"[{DX}] loading chunks ...")
    texts: list[str] = []
    with chunks_f.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            texts.append(json.loads(line).get("text", ""))
    n_chunks = len(texts)
    print(f"[{DX}] chunks={n_chunks} queries={len(queries)}")

    report: list[str] = []
    report.append(f"Phase B filter report — {DX}")
    report.append(f"chunks={n_chunks} source_queries={len(queries)}")
    report.append(f"MIN_HITS={MIN_HITS} GENERIC_FRAC={GENERIC_FRAC} TARGET={TARGET}")

    kept: list[dict] = []
    drop_symbol = drop_block = drop_low = drop_generic = 0
    for q in queries:
        qt = q.get("query_text", "")
        if is_junk(qt):
            drop_symbol += 1
            report.append(f"  DROP symbol   {q['query_id']} qt={qt!r}")
            continue
        if in_blocklist(qt):
            drop_block += 1
            report.append(f"  DROP blocklist {q['query_id']} qt={qt!r}")
            continue
        forms = surface_forms(q, aliases.get(q["concept_id"], []))
        if not forms:
            drop_low += 1
            report.append(f"  DROP noforms   {q['query_id']}")
            continue
        n_hits, _ = count_hits(texts, forms)
        q["_hits"] = n_hits
        q["_hit_frac"] = n_hits / n_chunks if n_chunks else 0.0
        if n_hits < MIN_HITS:
            drop_low += 1
            report.append(f"  DROP lowhit    {q['query_id']} hits={n_hits} forms={forms}")
            continue
        if q["_hit_frac"] > GENERIC_FRAC:
            drop_generic += 1
            report.append(
                f"  DROP generic   {q['query_id']} hits={n_hits} frac={q['_hit_frac']:.3f} forms={forms}"
            )
            continue
        kept.append(q)

    report.append("")
    report.append(
        f"kept_after_filters={len(kept)} "
        f"drop_symbol={drop_symbol} drop_block={drop_block} "
        f"drop_low={drop_low} drop_generic={drop_generic}"
    )

    final = stratify(kept, TARGET)
    if len(final) > MAX_KEEP:
        final = final[:MAX_KEEP]

    for q in final:
        q.pop("_hits", None)
        q.pop("_hit_frac", None)

    out_f = gold / f"queries_{DX}_eval.jsonl"
    with out_f.open("w", encoding="utf-8") as fh:
        for q in final:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    lang_c = Counter(q["lang"] for q in final)
    depth_c = Counter(q["depth"] for q in final)
    report.append(f"final_n={len(final)} -> {out_f}")
    report.append(f"final lang={dict(lang_c)}")
    report.append(f"final depth={dict(sorted(depth_c.items()))}")
    report.append("final hit-count distribution:")
    hc = Counter(q.get("_hits", 0) for q in kept if q["query_id"] in {x["query_id"] for x in final})
    report.append(f"  {dict(sorted(hc.items()))}")

    rep_f = gold / f"queries_{DX}_eval_report.txt"
    rep_f.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[{DX}] wrote {len(final)} queries -> {out_f}")
    print(f"[{DX}] report -> {rep_f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["D1", "D2", "D3"])
    args = ap.parse_args()
    run(args.domain)


if __name__ == "__main__":
    main()
