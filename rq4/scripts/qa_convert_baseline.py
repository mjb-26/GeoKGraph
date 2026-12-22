"""Convert external baseline outputs to the canonical RQ4 prediction JSONL schema."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from scripts.utils import ensure_dir, qa_methods


def convert(
    records: Iterable[dict[str, Any]],
    method: str,
    default_domain: str | None,
) -> list[dict[str, Any]]:
    converted = []
    for rec in records:
        out = dict(rec)

        if "question_id" not in out:
            for k in ("id", "qid", "question", "query_id"):
                if k in out:
                    out["question_id"] = out.pop(k)
                    break

        if "domain" not in out and default_domain is not None:
            out["domain"] = default_domain

        if "answer" not in out:
            for k in ("response", "output", "prediction", "generated_answer"):
                if k in out:
                    out["answer"] = out.pop(k)
                    break

        if "citations" not in out:
            for k in ("citation", "sources", "evidence", "retrieved_chunks"):
                if k in out:
                    out["citations"] = out.pop(k)
                    break
        if "citations" not in out:
            out["citations"] = []

        if "latency_s" not in out:
            for k in ("latency", "latency_ms", "time_s", "elapsed_s"):
                if k in out:
                    val = out.pop(k)
                    if k == "latency_ms":
                        val = float(val) / 1000.0
                    out["latency_s"] = float(val)
                    break
        if "latency_s" not in out:
            out["latency_s"] = 0.0

        if "accuracy" not in out:
            for k in ("score", "acc", "correctness"):
                if k in out:
                    out["accuracy"] = float(out.pop(k))
                    break
        if "faithfulness" not in out and out.get("faith") is not None:
            out["faithfulness"] = float(out.pop("faith"))
        if "citation_precision" not in out:
            for k in ("citation_p", "cite_p", "citation_score"):
                if k in out:
                    out["citation_precision"] = float(out.pop(k))
                    break

        if "question_type" not in out:
            out["question_type"] = "factual"

        out["method"] = method
        converted.append(out)
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert baseline output to RQ4 schema.")
    parser.add_argument("--input", required=True, help="Raw baseline output file")
    parser.add_argument("--method", required=True, help="Canonical method key from global.yaml")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--default-domain", default=None, help="Domain if missing from records")
    args = parser.parse_args()

    method_specs = qa_methods()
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
