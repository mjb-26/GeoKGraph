"""LLM-as-annotator for RQ2 acceptance. Label the output as LLM-judged."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS, artifact_path, judge_name
from scripts.llm_helper import chat, map_concurrent
from scripts.run_phase5_domain import _load_key
from scripts.utils import data_path, ontology_methods, read_jsonl


def system_prompt(domain: str) -> str:
    return (
        "You are a senior geologist reviewing candidate additions to a "
        f"{judge_name(domain)}. Judge each candidate artifact strictly."
    )


def user_prompt(rec: dict) -> str:
    return f"""Judge whether the following ontology artifact should be ACCEPTED into a {judge_name(rec['domain'])}.

Artifact type: {rec['artifact_type']}
{describe(rec)}

Supporting evidence from the corpus:
{evidence_block(rec)}

Acceptance criteria:
- The artifact is geologically correct and meaningful for this domain.
- If evidence is provided, the artifact must be supported by it.
- The artifact should not be trivially wrong, vague, or malformed.

Answer with a JSON object: {{"verdict": "accept" or "reject", "reason": "<one sentence>"}}"""


def describe(rec: dict) -> str:
    kind = rec["artifact_type"]
    if kind == "concept":
        return (
            f"Concept: {rec.get('label_en') or ''} / {rec.get('label_zh') or ''}\n"
            f"Proposed parent: {rec.get('parent_concept')}"
        )
    if kind in ("relation", "taxonomy_relation"):
        return (
            f"Relation: {rec.get('source')} --[{rec.get('relation_type')}]--> "
            f"{rec.get('target')}"
        )
    if kind == "axiom":
        return f"Axiom: {rec.get('statement')}\nAbout: {rec.get('about')}"
    return json.dumps(rec, ensure_ascii=False)[:400]


def evidence_block(rec: dict) -> str:
    items = rec.get("evidence_text") or []
    if not items:
        return "(no evidence)"
    return "\n".join(f"[{item['chunk_id']}] {item['text']}" for item in items)[:2500]


def parse_verdict(text) -> bool | None:
    if isinstance(text, (tuple, list)):
        text = next((part for part in reversed(text) if isinstance(part, str)), None)
    if not isinstance(text, str):
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0)).get("verdict") == "accept"
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    _load_key()

    sample = read_jsonl(Path(args.sample))
    print(f"Judging {len(sample)} artifacts")

    def judge(rec):
        return chat(
            user_prompt(rec),
            system=system_prompt(rec["domain"]),
            max_tokens=200,
        )

    domains = sorted({rec["domain"] for rec in sample})
    raw_name = f"{'_'.join(domains)}_llm_judge_raw.jsonl"
    gold_name = f"{'_'.join(domains)}_llm_judge.jsonl"
    raw_path = data_path("gold", "ontology", raw_name)
    verdicts: dict[str, bool] = {}
    with open(raw_path, "w", encoding="utf-8") as raw:
        for i, result in map_concurrent(judge, sample, workers=args.workers):
            rec = sample[i]
            if isinstance(result, Exception):
                print(f"  error on {rec['artifact_id']}: {result}")
                raw.write(json.dumps({"artifact_id": rec["artifact_id"], "error": str(result)},
                                     ensure_ascii=False) + "\n")
                continue
            raw.write(json.dumps({"artifact_id": rec["artifact_id"], "text": result},
                                 ensure_ascii=False) + "\n")
            parsed = parse_verdict(result)
            if parsed is not None:
                verdicts[rec["artifact_id"]] = parsed
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(sample)}")

    print(f"Accepted {sum(verdicts.values())}/{len(verdicts)}")
    gold_path = data_path("gold", "ontology", gold_name)
    with open(gold_path, "w", encoding="utf-8") as handle:
        for rec in sample:
            if rec["artifact_id"] not in verdicts:
                continue
            item = {k: v for k, v in rec.items() if k != "evidence_text"}
            item["expert_accept"] = verdicts[rec["artifact_id"]]
            item["judge"] = "llm_deepseek_v3.2"
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote gold labels to {gold_path}")

    if args.merge:
        methods = ontology_methods(main_table_only=True)
        file_of = {key: spec["artifact_file"] for key, spec in methods.items()}
        by_key: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
        for rec in sample:
            if rec["artifact_id"] in verdicts:
                by_key[(rec["domain"], rec["method"])][rec["artifact_id"]] = (
                    verdicts[rec["artifact_id"]]
                )
        for (domain, method), domain_verdicts in by_key.items():
            filename = file_of.get(method)
            if not filename:
                continue
            path = artifact_path(domain, filename)
            if not path.exists():
                continue
            recs = read_jsonl(path)
            changed = False
            for rec in recs:
                if rec["artifact_id"] in domain_verdicts:
                    rec["expert_accept"] = domain_verdicts[rec["artifact_id"]]
                    changed = True
                elif rec.get("expert_accept") is not None and rec["artifact_id"] not in domain_verdicts:
                    rec["expert_accept"] = None
                    changed = True
            if changed:
                with open(path, "w", encoding="utf-8") as handle:
                    for rec in recs:
                        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"  merged verdicts into {path}")


if __name__ == "__main__":
    main()
