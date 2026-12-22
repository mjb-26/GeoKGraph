"""Channel A: lexical concept tagging (dictionary / surface-form match)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

from scripts.utils import read_jsonl, result_path


def load_dictionary(path: Path) -> Dict[str, List[str]]:
    """Return concept_id -> list of surface forms."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mapping: Dict[str, List[str]] = {}
    if isinstance(data, dict) and "concepts" in data:
        records = data["concepts"]
    elif isinstance(data, list):
        records = data
    else:
        records = None
    if records is not None:
        for c in records:
            cid = c.get("id") or c.get("concept_id")
            if not cid:
                continue
            forms = [c.get("label", cid)] + list(c.get("aliases", []))
            mapping[cid] = [x for x in forms if x]
        return mapping
    for cid, forms in data.items():
        mapping[cid] = list(forms) if isinstance(forms, list) else [forms]
    return mapping


def lexical_tag(text: str, dictionary: Dict[str, List[str]], threshold: float = 0.65):
    text_l = text.lower()
    scored = []
    for cid, forms in dictionary.items():
        hit = False
        for form in forms:
            if form and form.lower() in text_l:
                hit = True
                break
        if hit:
            scored.append({"concept_id": cid, "confidence": max(threshold, 0.90)})
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="ABC Channel A: lexical tagging.")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--dictionary", default="data/processed/concept_dictionary.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "abc_channel_a.jsonl")
    chunks_path = Path(args.chunks)
    dict_path = Path(args.dictionary)
    if not dict_path.exists():
        alt = Path("data/processed/ontology.json")
        if alt.exists():
            dict_path = alt

    if chunks_path.exists() and dict_path.exists():
        dictionary = load_dictionary(dict_path)
        chunks = read_jsonl(chunks_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                scored = lexical_tag(chunk.get("text", ""), dictionary)
                rec = {
                    "chunk_id": chunk["chunk_id"],
                    "concepts": [s["concept_id"] for s in scored],
                    "scored_concepts": scored,
                    "channel": "A",
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Channel A predictions written to {out_path}")
        return

    raise SystemExit(f"Missing chunks or concept dictionary. Refusing to write a simulated run to {out_path}.")


if __name__ == "__main__":
    main()
