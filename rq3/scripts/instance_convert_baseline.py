"""Convert external baseline outputs to the canonical RQ3 prediction JSONL schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from scripts.utils import ensure_dir, instance_methods


def convert(
    records: Iterable[dict[str, Any]],
    method: str,
    default_domain: str | None,
) -> list[dict[str, Any]]:
    converted = []
    for rec in records:
        out = dict(rec)

        if "chunk_id" not in out:
            for k in ("id", "chunk", "doc_id", "text_id"):
                if k in out:
                    out["chunk_id"] = out.pop(k)
                    break

        if "domain" not in out and default_domain is not None:
            out["domain"] = default_domain

        if "entities" not in out:
            for k in ("entity_list", "extracted_entities", "mentions"):
                if k in out:
                    out["entities"] = out.pop(k)
                    break
        if "entities" not in out:
            out["entities"] = []

        if "relations" not in out:
            for k in ("relation_list", "extracted_relations", "triples", "edges"):
                if k in out:
                    out["relations"] = out.pop(k)
                    break
        if "relations" not in out:
            out["relations"] = []

        norm_entities = []
        for ent in out["entities"]:
            if isinstance(ent, str):
                norm_entities.append({"mention": ent, "type": "unknown", "entity_id": ent})
                continue
            e = dict(ent)
            if "mention" not in e:
                for k in ("text", "name", "surface", "span"):
                    if k in e:
                        e["mention"] = e.pop(k)
                        break
            if "type" not in e:
                for k in ("entity_type", "class", "label"):
                    if k in e:
                        e["type"] = e.pop(k)
                        break
            if "entity_id" not in e:
                for k in ("id", "kb_id", "uri"):
                    if k in e:
                        e["entity_id"] = e.pop(k)
                        break
            if "entity_id" not in e:
                e["entity_id"] = e.get("mention", "unknown")
            norm_entities.append(e)
        out["entities"] = norm_entities

        norm_relations = []
        for rel in out["relations"]:
            if isinstance(rel, (list, tuple)) and len(rel) >= 3:
                norm_relations.append(
                    {"head": rel[0], "relation": rel[1], "tail": rel[2]}
                )
                continue
            r = dict(rel)
            if "head" not in r:
                for k in ("subject", "source", "head_entity", "arg1"):
                    if k in r:
                        r["head"] = r.pop(k)
                        break
            if "relation" not in r:
                for k in ("predicate", "relation_type", "type", "label"):
                    if k in r:
                        r["relation"] = r.pop(k)
                        break
            if "tail" not in r:
                for k in ("object", "target", "tail_entity", "arg2"):
                    if k in r:
                        r["tail"] = r.pop(k)
                        break
            norm_relations.append(r)
        out["relations"] = norm_relations

        out["method"] = method
        converted.append(out)
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert baseline output to RQ3 schema.")
    parser.add_argument("--input", required=True, help="Raw baseline output file")
    parser.add_argument("--method", required=True, help="Canonical method key from global.yaml")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--default-domain", default=None, help="Domain if missing from records")
    args = parser.parse_args()

    method_specs = instance_methods()
    if args.method not in method_specs:
        raise ValueError(f"Unknown method '{args.method}'. Choose from: {list(method_specs)}")

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        records = []
    elif text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]

    converted = convert(records, args.method, args.default_domain)

    output_path = Path(args.output)
    ensure_dir(output_path.parent)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in converted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Converted {len(converted)} records for {args.method} → {output_path}")


if __name__ == "__main__":
    main()
