"""Generate ontology candidates without corpus retrieval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS, artifact_path, display_name, prompt_name
from scripts.llm_helper import chat, map_concurrent, extract_json_array
from scripts.utils import data_path, read_jsonl, result_path


def system_prompt(domain: str) -> str:
    return (
        f"You are an expert geologist specializing in {prompt_name(domain)}. "
        "You expand domain ontologies from your own knowledge. "
        "Answer ONLY with a JSON array, no prose."
    )


def load_seed(domain: str) -> dict:
    for rec in read_jsonl(data_path("processed", "ontology_seed.jsonl")):
        if rec.get("domain") == domain:
            return rec
    raise ValueError(f"No seed for domain {domain}")


def concept_label(c: dict) -> str:
    lab = c.get("label") or c.get("label_zh") or c.get("label_en") or ""
    en = c.get("label_en") or ""
    if en and en not in lab:
        return f"{lab} ({en})"
    return lab


def prompt_batch(labels: list[str], n_concepts: int, n_relations: int,
                 n_axioms: int, domain_name: str) -> str:
    label_list = "\n".join(f"- {l}" for l in labels)
    return f"""Here are concepts from an existing ontology about {domain_name}:

{label_list}

Using ONLY your own geological knowledge (no external documents), propose NEW artifacts that could extend this ontology. Requirements:
- Propose up to {n_concepts} new CONCEPTS: {{"type": "concept", "label_zh": "<Chinese label>", "label_en": "<English label>", "parent": "<label of a parent concept, either from the list above or a new one>"}}
- Propose up to {n_relations} new RELATIONS: {{"type": "relation", "source": "<concept label>", "target": "<concept label>", "relation_type": "<relation name>"}}
- Propose up to {n_axioms} new AXIOMS (domain rules/constraints): {{"type": "axiom", "statement": "<natural language statement>", "about": "<concept label it constrains>"}}
- Do NOT simply repeat concepts already in the list above (new artifacts only).
- Use the original language of labels where possible; give both Chinese and English when you can.

Return a single JSON array of these objects."""


def main() -> None:
    parser = argparse.ArgumentParser(description="REAL LLM-only ontology expansion.")
    parser.add_argument("--domain", required=True, choices=DOMAIN_IDS)
    parser.add_argument("--seed", default="data/processed/ontology_seed.jsonl")
    parser.add_argument("--output", default=None,
                        help="Default: results/runs/DX/ontology_llm_only.jsonl")
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve seed and print batch plan; do not call the LLM")
    parser.add_argument("--n-concepts", type=int, default=120)
    parser.add_argument("--n-relations", type=int, default=60)
    parser.add_argument("--n-axioms", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=150,
                        help="Seed labels per prompt batch")
    parser.add_argument("--per-batch-concepts", type=int, default=25)
    parser.add_argument("--per-batch-relations", type=int, default=15)
    parser.add_argument("--per-batch-axioms", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", default=None,
                        help="Optional raw LLM output file to resume/extend")
    args = parser.parse_args()

    seed = load_seed(args.domain)
    labels = [concept_label(c) for c in seed["concepts"]]
    print(f"Seed {args.domain} ({display_name(args.domain)}): {len(labels)} concepts")

    batches = [labels[i:i + args.batch_size]
               for i in range(0, len(labels), args.batch_size)]
    print(f"{len(batches)} prompt batches")

    raw_path = artifact_path(args.domain, f"raw_llm_only_{args.domain}.jsonl")
    done_batches = set()
    if args.resume and raw_path.exists():
        for rec in read_jsonl(raw_path):
            done_batches.add(rec.get("batch"))

    if args.dry_run:
        print(f"dry-run domain={args.domain} prompt={prompt_name(args.domain)!r}")
        print(f"  batches={len(batches)} raw={raw_path}")
        return

    def run_batch(idx_labels):
        idx, blabels = idx_labels
        p = prompt_batch(blabels, args.per_batch_concepts,
                         args.per_batch_relations, args.per_batch_axioms,
                         prompt_name(args.domain))
        return idx, chat(p, system=system_prompt(args.domain), max_tokens=4096)

    todo = [(i, b) for i, b in enumerate(batches) if i not in done_batches]
    print(f"Batches to run: {len(todo)} (skipping {len(done_batches)} done)")

    with open(raw_path, "a", encoding="utf-8") as raw:
        for i, res in map_concurrent(run_batch, todo, workers=args.workers):
            if isinstance(res, Exception):
                print(f"  batch error: {res}")
                continue
            idx, text = res
            raw.write(json.dumps({"batch": idx, "text": text},
                                 ensure_ascii=False) + "\n")
            raw.flush()
            print(f"  batch {idx} done ({len(text)} chars)")

    artifacts = []
    seen = set()
    idx = 1
    for rec in read_jsonl(raw_path):
        arr = extract_json_array(rec["text"]) or []
        for item in arr:
            t = item.get("type")
            if t == "concept":
                key = ("concept", (item.get("label_zh") or "").strip(),
                       (item.get("label_en") or "").strip())
                if not (item.get("label_zh") or item.get("label_en")):
                    continue
                if key in seen:
                    continue
                seen.add(key)
                artifacts.append({
                    "artifact_id": f"ONT-{args.domain}-LLM-{idx:04d}",
                    "domain": args.domain,
                    "method": "LLM_only",
                    "artifact_type": "concept",
                    "label_en": item.get("label_en") or None,
                    "label_zh": item.get("label_zh") or None,
                    "parent_concept": item.get("parent"),
                    "source": None, "target": None, "relation_type": None,
                    "statement": None,
                    "support_chunks": [],
                    "expert_accept": None,
                    "redundant_with": None,
                    "hierarchy_valid": None,
                })
            elif t == "relation":
                if not (item.get("source") and item.get("target")
                        and item.get("relation_type")):
                    continue
                key = ("relation", item["source"].strip(),
                       item["relation_type"].strip(), item["target"].strip())
                if key in seen:
                    continue
                seen.add(key)
                artifacts.append({
                    "artifact_id": f"ONT-{args.domain}-LLM-{idx:04d}",
                    "domain": args.domain,
                    "method": "LLM_only",
                    "artifact_type": "relation",
                    "label_en": None, "label_zh": None, "parent_concept": None,
                    "source": item["source"].strip(),
                    "target": item["target"].strip(),
                    "relation_type": item["relation_type"].strip(),
                    "statement": None,
                    "support_chunks": [],
                    "expert_accept": None,
                    "redundant_with": None,
                    "hierarchy_valid": None,
                })
            elif t == "axiom":
                if not item.get("statement"):
                    continue
                key = ("axiom", item["statement"].strip()[:200])
                if key in seen:
                    continue
                seen.add(key)
                artifacts.append({
                    "artifact_id": f"ONT-{args.domain}-LLM-{idx:04d}",
                    "domain": args.domain,
                    "method": "LLM_only",
                    "artifact_type": "axiom",
                    "label_en": None, "label_zh": None, "parent_concept": None,
                    "source": None, "target": None, "relation_type": None,
                    "statement": item["statement"].strip(),
                    "about": item.get("about"),
                    "support_chunks": [],
                    "expert_accept": None,
                    "redundant_with": None,
                    "hierarchy_valid": None,
                })
            idx += 1

    budget = {"concept": args.n_concepts, "relation": args.n_relations,
              "axiom": args.n_axioms}
    counts = {"concept": 0, "relation": 0, "axiom": 0}
    final = []
    for a in artifacts:
        t = a["artifact_type"]
        if counts[t] < budget[t]:
            counts[t] += 1
            final.append(a)

    out_path = (
        Path(args.output)
        if args.output
        else artifact_path(args.domain, "ontology_llm_only.jsonl")
    )
    with open(out_path, "w", encoding="utf-8") as f:
        for a in final:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"Wrote {len(final)} artifacts {counts} to {out_path}")


if __name__ == "__main__":
    main()
