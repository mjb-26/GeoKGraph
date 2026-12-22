"""Convert RQ2 LLM-only artifacts into the RQ4 ontology JSON shape."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.cascade_paths import condition_dir, link_clean_files
from scripts.utils import REPO_ROOT, global_config, read_jsonl


def convert_llm_only(domain: str) -> dict:
    pattern = global_config()["upstream"]["rq2"]["llm_only"]
    src = (REPO_ROOT / pattern.format(domain=domain)).resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    records = read_jsonl(src)
    concepts = []
    n = 0
    seen = set()
    for rec in records:
        if rec.get("artifact_type") not in (None, "concept", "class"):
            continue
        label = (rec.get("label_zh") or rec.get("label_en") or rec.get("label") or "").strip()
        if not label:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        n += 1
        aliases = []
        other = (rec.get("label_en") or "").strip()
        if other and other.lower() != label.lower():
            aliases.append(other)
        concepts.append(
            {
                "id": rec.get("artifact_id") or f"{domain}-LLM-{n:04d}",
                "label": label,
                "aliases": aliases,
                "domain": domain,
                "depth": 0,
                "properties": {
                    "source": "rq2_llm_only",
                    "parent_concept": rec.get("parent_concept"),
                    "support_chunks": rec.get("support_chunks") or [],
                    "redundant_with": rec.get("redundant_with"),
                },
            }
        )
    return {
        "concepts": concepts,
        "source": str(src),
        "n_source_records": len(records),
        "valid_gate": False,
    }


def write_ontology(domain: str, condition: str = "l2_off") -> Path:
    dest = condition_dir(condition, domain)
    dest.mkdir(parents=True, exist_ok=True)
    onto = convert_llm_only(domain)
    path = dest / f"ontology_{domain}.json"
    path.write_text(json.dumps(onto, ensure_ascii=False, indent=2), encoding="utf-8")
    link_clean_files(dest, domain, skip={f"ontology_{domain}.json"})
    print(f"L2 {domain}: {len(onto['concepts'])} LLM-only concepts -> {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="D1,D2,D3")
    ap.add_argument("--condition", default="l2_off")
    args = ap.parse_args()
    for domain in [d.strip() for d in args.domains.split(",") if d.strip()]:
        write_ontology(domain, args.condition)


if __name__ == "__main__":
    main()
