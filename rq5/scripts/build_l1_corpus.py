"""Synthetic ungoverned D1 corpus: flatten, fixed-window rechunk, 3% OCR noise.

Not authentic raw OCR. Writes a clean-span ↔ degraded-chunk map.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from scripts.cascade_paths import condition_dir, link_clean_files, rq4_processed
from scripts.utils import global_config, write_jsonl

OCR_SUBSTITUTIONS = {
    "o": "0", "O": "0", "l": "1", "I": "1", "e": "c", "c": "e", "rn": "m", "m": "rn",
}
SECTION_RE = re.compile(r"\\(?:section|subsection|begin|end)\*?\{[^}]*\}")
WS_RE = re.compile(r"\s+")


def flatten_text(text: str) -> str:
    text = SECTION_RE.sub(" ", text or "")
    text = text.replace("\n", " ")
    return WS_RE.sub(" ", text).strip()


def ocr_noise(text: str, rng: random.Random, rate: float) -> str:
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
    return "".join(out)


def windows(text: str, window: int, stride: int) -> list[tuple[int, int, str]]:
    if not text:
        return []
    if len(text) <= window:
        return [(0, len(text), text)]
    spans = []
    start = 0
    while start < len(text):
        end = min(len(text), start + window)
        spans.append((start, end, text[start:end]))
        if end >= len(text):
            break
        start += stride
    return spans


def overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def build_d1(dest_condition: str = "l1_off") -> Path:
    cfg = global_config()
    l1 = cfg.get("l1", {})
    rate = float(l1.get("corruption_rate", 0.03))
    window = int(l1.get("window_chars", 800))
    stride = int(l1.get("stride_chars", 700))
    rng = random.Random(int(cfg["project"]["seed"]))

    src_chunks = []
    with (rq4_processed() / "D1" / "chunks_D1.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                src_chunks.append(json.loads(line))

    by_doc: dict[str, list[dict]] = defaultdict(list)
    for rec in src_chunks:
        by_doc[rec["doc_id"]].append(rec)
    for recs in by_doc.values():
        recs.sort(key=lambda r: r["chunk_id"])

    degraded = []
    span_map = []
    n = 0
    for doc_id, recs in by_doc.items():
        offsets = []
        pieces = []
        pos = 0
        for rec in recs:
            flat = flatten_text(rec.get("text", ""))
            offsets.append((pos, pos + len(flat), rec["chunk_id"], rec.get("section")))
            pieces.append(flat)
            pos += len(flat) + 1
        joined = " ".join(pieces)
        for start, end, raw in windows(joined, window, stride):
            n += 1
            cid = f"D1-L1-{n:04d}"
            noisy = ocr_noise(raw, rng, rate)
            overlaps = []
            for c0, c1, clean_id, _section in offsets:
                ov = overlap(start, end, c0, c1)
                if ov > 0:
                    overlaps.append({"clean_chunk_id": clean_id, "overlap_chars": ov})
            overlaps.sort(key=lambda x: -x["overlap_chars"])
            degraded.append(
                {
                    "chunk_id": cid,
                    "domain": "D1",
                    "doc_id": doc_id,
                    "text": noisy,
                    "language": "mixed",
                    "ocr_quality": "synthetic_ungoverned",
                    "figure_derived": False,
                    "section": None,
                    "governance": "none",
                    "degraded_from_doc": doc_id,
                    "source": recs[0].get("source"),
                }
            )
            span_map.append(
                {
                    "degraded_chunk_id": cid,
                    "doc_id": doc_id,
                    "start": start,
                    "end": end,
                    "clean_overlaps": overlaps,
                }
            )

    dest = condition_dir(dest_condition, "D1")
    dest.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest / "chunks_D1.jsonl", degraded)
    (dest / "l1_span_map.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in span_map),
        encoding="utf-8",
    )
    link_clean_files(dest, "D1", skip={"chunks_D1.jsonl", "embeddings_D1.parquet"})
    meta = {
        "condition": dest_condition,
        "n_clean_chunks": len(src_chunks),
        "n_degraded_chunks": len(degraded),
        "corruption_rate": rate,
        "window_chars": window,
        "stride_chars": stride,
        "authentic_ocr": False,
    }
    (dest / "l1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"L1 D1: {len(src_chunks)} clean → {len(degraded)} degraded -> {dest}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="l1_off")
    args = ap.parse_args()
    build_d1(args.condition)


if __name__ == "__main__":
    main()
