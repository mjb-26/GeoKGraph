"""Identify schema coverage gaps in proposed triples."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scripts import llm_helper
from scripts.domain_paths import chunks_path, domain_result_dir, require_domain
from scripts.llm_extract_core import _extract_json_object
from scripts.schema_validate import SchemaValidator

GUIDED_MODES = ["sharded", "gen_constraints", "posthoc", "geokgraph_full"]

CATEGORIES = ["coverage_gap", "wrong_type", "hallucination", "endpoint_noise"]


def collect_violations(pred_dir: Path) -> list[dict]:
    rows = []
    for mode in GUIDED_MODES:
        path = pred_dir / f"extract_{mode}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["chunk_id"] not in CHUNKS:
                continue
            for x in rec.get("proposed_relations", []):
                if x.get("valid"):
                    continue
                rows.append({
                    "mode": mode,
                    "chunk_id": rec["chunk_id"],
                    "head": x["head"], "relation": x["relation"], "tail": x["tail"],
                    "violation": x.get("violation", ""),
                    "chunk_text": CHUNKS[rec["chunk_id"]][:1200],
                })
    return rows


CLASSIFY_SYSTEM = (
    "You are auditing schema violations from a geoscience extraction system. "
    "Classify each violation precisely. Output ONLY valid JSON."
)


def build_classify_prompt(v: dict, validator: SchemaValidator) -> str:
    vocab = ", ".join(validator.relation_vocab)
    return f"""SCHEMA RELATION VOCABULARY (25 types): {vocab}

VIOLATION from mode={v['mode']}:
- triple: ({v['head']}) --[{v['relation']}]--> ({v['tail']})
- validator reason: {v['violation']}

SOURCE CHUNK (excerpt):
\"\"\"
{v['chunk_text']}
\"\"\"

Classify this violation into exactly one category:
- "coverage_gap": the chunk explicitly states this relation, it is legitimate geology, but the schema cannot express it (no relation type and/or no domain-range pattern fits)
- "wrong_type": the relation IS in the schema vocabulary (or has an obvious equivalent), but the entity was assigned a type that doesn't match the pattern's domain/range
- "hallucination": the chunk does NOT actually state this relation
- "endpoint_noise": the head or tail is a broken/unresolved mention (truncation, table artifact, etc.)

Also answer: does the schema contain ANY relation type semantically close to "{v['relation']}"? (yes:<closest> / no)

Return JSON: {{"category": "...", "close_relation": "yes:<...>|no", "rationale": "<one sentence>"}}"""


def main() -> None:
    global CHUNKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="D2", help="D1|D2|D3")
    ap.add_argument("--n", type=int, default=40, help="violations to sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    domain = require_domain(args.domain)
    pred_dir = domain_result_dir(domain)
    out_path = pred_dir / "schema_coverage_audit.jsonl"
    summary_path = pred_dir / "schema_coverage_summary.md"

    CHUNKS = {json.loads(l)["chunk_id"]: json.loads(l)["text"]
              for l in open(chunks_path(domain), encoding="utf-8") if l.strip()}
    validator = SchemaValidator(domain=domain)

    violations = collect_violations(pred_dir)
    print(f"Total violations in guided modes: {len(violations)}")
    rng = random.Random(args.seed)
    by_mode: dict[str, list] = {}
    for v in violations:
        by_mode.setdefault(v["mode"], []).append(v)
    sample = []
    for mode, group in sorted(by_mode.items()):
        rng.shuffle(group)
        k = max(1, round(args.n * len(group) / len(violations)))
        sample.extend(group[:k])
    sample = sample[: args.n]
    print(f"Sampled {len(sample)} across {len(by_mode)} modes")

    def classify(v):
        raw = llm_helper.chat(build_classify_prompt(v, validator),
                              system=CLASSIFY_SYSTEM, max_tokens=512)
        parsed = _extract_json_object(raw) or {}
        v["category"] = parsed.get("category", "unparsed")
        v["close_relation"] = parsed.get("close_relation", "")
        v["rationale"] = parsed.get("rationale", "")
        return v

    results, done_ids = [], set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                results.append(r)
                done_ids.add((r["mode"], r["chunk_id"], r["head"], r["relation"], r["tail"]))
    todo = [v for v in sample
            if (v["mode"], v["chunk_id"], v["head"], v["relation"], v["tail"]) not in done_ids]
    print(f"{len(results)} cached, {len(todo)} to classify")

    if todo:
        with open(out_path, "a", encoding="utf-8") as f:
            for i, res in enumerate(llm_helper.map_concurrent(classify, todo, workers=args.workers)):
                idx, r = res
                if isinstance(r, Exception):
                    print(f"ERROR: {r}")
                    continue
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                results.append(r)

    from collections import Counter
    cats = Counter(r.get("category", "?") for r in results)
    total = sum(cats.values())
    lines = [f"# Schema-coverage audit (RQ3 {domain}, LLM-assisted — human reviewable)",
             "",
             f"Violations in guided modes: {len(violations)}; sampled: {len(results)}",
             "",
             "| Category | Count | Share |",
             "|---|---|---|"]
    for c in CATEGORIES + ["unparsed"]:
        if cats.get(c):
            lines.append(f"| {c} | {cats[c]} | {cats[c] / total:.1%} |")
    wrong = cats.get("wrong_type", 0)
    hall = cats.get("hallucination", 0)
    cov = cats.get("coverage_gap", 0)
    lines += ["",
              f"**Headline: of {total} selected illegal triples, "
              f"{wrong}/{total} are wrong type, {hall}/{total} are predicates outside the permitted schema, "
              f"and {cov}/{total} are relations not represented in the tested schema. "
              f"This sample does not establish overall ontology completeness or relation-extraction accuracy.**",
              "",
              f"Per-violation rows: {out_path} — "
              "each has mode/chunk/triple/violation/category/rationale + chunk excerpt for human overrule."]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    CHUNKS: dict[str, str] = {}
    main()
