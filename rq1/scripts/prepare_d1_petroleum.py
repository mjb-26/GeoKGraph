"""Prepare petroleum documents and chunks."""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import data_path, domain_processed_dir, ensure_dir, write_jsonl  # noqa: E402

RAW_PETROLEUM = Path(__file__).resolve().parents[2] / "data" / "petroleum"

HAN_RE = re.compile(r"[一-鿿]")
LATIN_RE = re.compile(r"[A-Za-z]")
FIGURE_RE = re.compile(r"(Fig\.|Figure|Table|图\s*\d|表\s*\d)")


def detect_language(text: str) -> str:
    han = len(HAN_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    total = han + latin
    if total == 0:
        return "en"
    return "zh" if han / total >= 0.2 else "en"


def is_figure_derived(text: str) -> bool:
    return bool(FIGURE_RE.search(text)) and len(text) < 800


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-chunks",
        default=str(domain_processed_dir("D1") / "chunks_D1.jsonl"),
        help="Output chunks JSONL path",
    )
    parser.add_argument(
        "--out-docs",
        default=str(domain_processed_dir("D1") / "documents_D1.jsonl"),
        help="Output documents JSONL path",
    )
    args = parser.parse_args()

    jsonl_files = sorted(RAW_PETROLEUM.rglob("*.jsonl"))
    if not jsonl_files:
        raise SystemExit(f"No JSONL files found under {RAW_PETROLEUM}")

    documents = []
    chunks = []
    lang_doc_counts: Counter = Counter()

    for doc_idx, fp in enumerate(jsonl_files, start=1):
        doc_id = f"D1-DOC{doc_idx:04d}"
        stem = fp.stem
        folder = fp.parent.name

        chunk_no = 0
        doc_text_parts = []
        doc_lang_counts: Counter = Counter()

        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                import json

                rec = json.loads(line)
                text = (rec.get("text") or "").strip()
                if not text:
                    continue
                chunk_no += 1
                lang = detect_language(text)
                doc_lang_counts[lang] += 1
                doc_text_parts.append(text)
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}-CH{chunk_no:04d}",
                        "domain": "D1",
                        "doc_id": doc_id,
                        "text": text,
                        "language": lang,
                        "ocr_quality": "high",
                        "figure_derived": is_figure_derived(text),
                        "section": (rec.get("title") or "").strip() or None,
                        "source": rec.get("source") or stem,
                    }
                )

        doc_lang = (
            "mixed"
            if doc_lang_counts["zh"] and doc_lang_counts["en"]
            else (doc_lang_counts.most_common(1)[0][0] if doc_lang_counts else "en")
        )
        lang_doc_counts[doc_lang] += 1
        documents.append(
            {
                "domain": "D1",
                "doc_id": doc_id,
                "title": stem,
                "pages": None,
                "native": True,
                "language": doc_lang,
                "text": "\n\n".join(doc_text_parts),
                "source_folder": folder,
                "source_file": fp.name,
            }
        )

    ensure_dir(Path(args.out_chunks).parent)
    write_jsonl(args.out_chunks, chunks)
    write_jsonl(args.out_docs, documents)

    print(f"Documents: {len(documents)}  (langs: {dict(lang_doc_counts)})")
    print(f"Chunks:    {len(chunks)}")
    print(f"  -> {args.out_docs}")
    print(f"  -> {args.out_chunks}")


if __name__ == "__main__":
    main()
