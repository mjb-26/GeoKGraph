"""Convert external ontology baseline output to the canonical RQ2 JSONL schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from scripts.utils import ontology_methods, read_jsonl, result_path, write_jsonl


def _records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise ValueError("Baseline output must be a JSON object, list, or JSONL")
    if "artifacts" in payload:
        return list(payload["artifacts"])
    records: list[dict[str, Any]] = []
    for concept in payload.get("concepts", payload.get("nodes", [])):
        records.append({**concept, "artifact_type": "concept"})
    for relation in payload.get("relations", payload.get("edges", [])):
        records.append({**relation, "artifact_type": "relation"})
    return records


def _support_chunks(record: dict[str, Any]) -> list[str]:
    value = record.get("support_chunks", record.get("evidence_chunks", []))
    if isinstance(value, str):
        return [value]
    return list(value or [])


def convert(
    records: Iterable[dict[str, Any]],
    method: str,
    default_domain: str | None,
) -> list[dict[str, Any]]:
    taxonomy_only = method in {"OLLM_taxonomy", "LLMs4OL_taxonomy"}
    converted = []
    for idx, record in enumerate(records, start=1):
        domain = record.get("domain", default_domain)
        if not domain:
            raise ValueError(
                f"Record {idx} has no domain; pass --domain when converting one domain"
            )
        artifact_type = record.get("artifact_type", record.get("type", "concept"))
        relation_type = record.get(
            "relation_type",
            record.get("predicate", record.get("relation")),
        )
        if taxonomy_only and artifact_type in {"relation", "edge"}:
            artifact_type = "taxonomy_relation"
            relation_type = relation_type or "is-a"
        elif artifact_type == "edge":
            artifact_type = "relation"

        converted.append(
            {
                "artifact_id": record.get(
                    "artifact_id", f"{method}-{domain}-{idx:06d}"
                ),
                "domain": domain,
                "method": method,
                "artifact_type": artifact_type,
                "label_en": record.get(
                    "label_en", record.get("label", record.get("name"))
                ),
                "label_zh": record.get("label_zh"),
                "parent_concept": record.get(
                    "parent_concept", record.get("parent")
                ),
                "source": record.get("source", record.get("subject")),
                "target": record.get("target", record.get("object")),
                "relation_type": relation_type,
                "support_chunks": _support_chunks(record),
                "expert_accept": record.get("expert_accept"),
                "redundant_with": record.get("redundant_with"),
                "hierarchy_valid": record.get("hierarchy_valid"),
            }
        )
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a baseline ontology output.")
    parser.add_argument("--method", required=True, choices=list(ontology_methods()))
    parser.add_argument("--input", required=True)
    parser.add_argument("--domain", choices=["D1", "D2", "D3"])
    parser.add_argument("--output")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing canonical file (useful for one-domain inputs)",
    )
    args = parser.parse_args()

    spec = ontology_methods()[args.method]
    output = result_path(
        "runs", Path(args.output).name if args.output else spec["artifact_file"]
    )
    converted = convert(_records(Path(args.input)), args.method, args.domain)
    if args.append and output.exists():
        converted = read_jsonl(output) + converted
    write_jsonl(output, converted)
    print(f"Wrote {len(converted)} canonical artifacts to {output}")


if __name__ == "__main__":
    main()
