"""Create a degraded L1 corpus from governed chunks."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from scripts.utils import data_path, ensure_dir, read_jsonl, set_seed, write_jsonl

OCR_SUBSTITUTIONS = {
    "o": "0",
    "O": "0",
    "l": "1",
    "I": "1",
    "e": "c",
    "c": "e",
    "rn": "m",
    "m": "rn",
}


def _ocr_noise(text: str, rng: random.Random, rate: float = 0.03) -> str:
    if not text:
        return text
    chars = list(text)
    i = 0
    out = []
    while i < len(chars):
        if i + 1 < len(chars) and rng.random() < rate:
            pair = chars[i] + chars[i + 1]
            if pair in OCR_SUBSTITUTIONS:
                out.append(OCR_SUBSTITUTIONS[pair])
                i += 2
                continue
        ch = chars[i]
        if rng.random() < rate and ch in OCR_SUBSTITUTIONS:
            out.append(OCR_SUBSTITUTIONS[ch])
        else:
            out.append(ch)
        i += 1
    noisy = "".join(out)
    # Drop some newlines to mimic missing layout.
    return noisy.replace("\n\n", " ").replace("\n", " ")


def degrade_record(rec: dict, rng: random.Random, mode: str) -> dict:
    out = dict(rec)
    text = out.get("text", "")
    if mode == "raw_ocr":
        out["text"] = _ocr_noise(text, rng)
        out["ocr_quality"] = "raw"
        out["figure_derived"] = False
        out.pop("language", None)
        out["governance"] = "none"
        out["degraded_from"] = rec.get("chunk_id")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Degrade governed chunks into raw-OCR L1.")
    parser.add_argument("--input", default="data/processed/chunks.jsonl")
    parser.add_argument("--output", default="data/processed/chunks_raw_ocr.jsonl")
    parser.add_argument("--mode", choices=["raw_ocr"], default="raw_ocr")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        raise FileNotFoundError(
            f"Clean chunks not found at {src}. "
            "Copy the governed chunks to rq5/data/processed/chunks.jsonl."
        )

    rng = random.Random(args.seed)
    records = read_jsonl(src)
    degraded = [degrade_record(rec, rng, args.mode) for rec in records]

    dest = Path(args.output)
    ensure_dir(dest.parent)
    write_jsonl(dest, degraded)
    print(f"Wrote {len(degraded)} degraded chunks to {dest}")


if __name__ == "__main__":
    main()
