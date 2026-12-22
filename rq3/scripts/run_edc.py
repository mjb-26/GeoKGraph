"""Run the EDC open extraction stage without canonicalization."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

EDC_ROOT = Path(__file__).resolve().parents[1] / "external" / "edc"

from scripts import llm_helper  # noqa: E402
from scripts.domain_paths import (  # noqa: E402
    chunks_path,
    expert_gold_path,
    extract_path,
    raw_path,
    require_domain,
)
from scripts.schema_validate import SchemaValidator  # noqa: E402

OIE_TEMPLATE = (EDC_ROOT / "prompt_templates" / "oie_template.txt").read_text(encoding="utf-8")
OIE_FEW_SHOT = (
    EDC_ROOT / "few_shot_examples" / "example" / "oie_few_shot_examples.txt"
).read_text(encoding="utf-8")


def _parse_triples(text: str) -> list[list[str]]:
    import ast
    import re as _re
    triples = []
    for m in _re.finditer(r"\[[^\[\]]+\]", text):
        try:
            t = ast.literal_eval(m.group(0))
            if isinstance(t, (list, tuple)) and len(t) >= 3:
                triples.append([str(t[0]), str(t[1]), str(t[2])])
        except (ValueError, SyntaxError):
            continue
    return triples


def extract_open(chunk: dict, domain: str) -> dict:
    prompt = OIE_TEMPLATE.replace("{few_shot_examples}", OIE_FEW_SHOT).replace(
        "{input_text}", chunk["text"][:4000]
    )
    raw = llm_helper.chat(prompt, max_tokens=3000)
    triples = _parse_triples(raw)
    cid = chunk["chunk_id"]
    entities, relations, eid = {}, [], 0
    for t in triples:
        if not (isinstance(t, (list, tuple)) and len(t) >= 3):
            continue
        h, r, o = str(t[0]), str(t[1]), str(t[2])
        if not h or not r or not o:
            continue
        for mention in (h, o):
            if mention not in entities:
                eid += 1
                entities[mention] = f"{cid}-E{eid:03d}"
        relations.append({
            "head": h, "relation": r, "tail": o,
            "head_resolved": True, "tail_resolved": True,
            "provenance_chunk": cid,
        })
    ents = [{"mention": m, "type": "", "entity_id": e} for m, e in entities.items()]
    return {
        "chunk_id": cid, "domain": domain, "method": "EDC",
        "entities": ents, "proposed_relations": relations,
        "dropped_relations": [], "relations": relations,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, help="D1|D2|D3")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    domain = require_domain(args.domain)
    chunks = {
        json.loads(l)["chunk_id"]: json.loads(l)
        for l in open(chunks_path(domain), encoding="utf-8") if l.strip()
    }
    gold_path = expert_gold_path(domain)
    if not gold_path.exists():
        raise SystemExit(
            f"No instance gold for {domain}. "
            "The manuscript table is results/tables/T_rq3_instance.md."
        )
    gold_ids = [json.loads(l)["chunk_id"]
                for l in open(gold_path, encoding="utf-8") if l.strip()]
    sample = [chunks[c] for c in gold_ids[: args.n] if c in chunks]
    print(f"{domain}: EDC on {len(sample)} gold-covered chunks")

    cache = raw_path(domain, "edc")
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["chunk_id"]] = rec
    todo = [c for c in sample if c["chunk_id"] not in done]
    print(f"{len(done)} cached, {len(todo)} to run")

    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "a", encoding="utf-8") as f:
            for i, res in llm_helper.map_concurrent(
                    lambda c: extract_open(c, domain), todo, workers=args.workers):
                if isinstance(res, Exception):
                    print(f"ERROR {todo[i]['chunk_id']}: {res}")
                    continue
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                done[res["chunk_id"]] = res

    validator = SchemaValidator(domain=domain)
    out = extract_path(domain, "edc")
    with open(out, "w", encoding="utf-8") as f:
        for c in sample:
            rec = done.get(c["chunk_id"])
            if not rec:
                continue
            ann = {"entities": rec["entities"],
                   "relations": [dict(r) for r in rec["proposed_relations"]]}
            validator.validate_record(ann)
            rec["proposed_relations"] = ann["relations"]
            rec["relations"] = ann["relations"]
            rec["domain"] = domain
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {sum(1 for c in sample if c['chunk_id'] in done)} records -> {out}")


if __name__ == "__main__":
    main()
