"""Prepare tectonics documents and chunks."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import data_path, domain_processed_dir, ensure_dir, write_jsonl  # noqa: E402

RAW_TECTONICS = Path(__file__).resolve().parents[2] / "data" / "structural-geology"

HEADING_RE = re.compile(
    r"^\\(?P<level>section|subsection|subsubsection)\*?\{(?P<title>[^}]*)\}\s*$",
    re.MULTILINE,
)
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


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown text into (section_title, section_text) pairs."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())] if text.strip() else []

    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("preamble", preamble))
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        title = m.group("title").strip()
        if body:
            sections.append((title, body))
    return sections


def pack_paragraphs(title: str, body: str, max_chars: int) -> list[tuple[str, str]]:
    """Split a long section body into paragraph-packed sub-chunks."""
    if len(body) <= max_chars:
        return [(title, body)]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    out: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_len = 0
    for p in paragraphs:
        if buf and buf_len + len(p) + 2 > max_chars:
            out.append((title, "\n\n".join(buf)))
            buf, buf_len = [], 0
        if len(p) > max_chars:
            for i in range(0, len(p), max_chars):
                out.append((title, p[i : i + max_chars]))
            continue
        buf.append(p)
        buf_len += len(p) + 2
    if buf:
        out.append((title, "\n\n".join(buf)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=5000,
        help="Sub-split sections longer than this on paragraph boundaries "
        "(same default as D2; record actual D3 doc/chunk counts after a run)",
    )
    parser.add_argument(
        "--out-chunks",
        default=str(domain_processed_dir("D3") / "chunks_D3.jsonl"),
        help="Output chunks JSONL path",
    )
    parser.add_argument(
        "--out-docs",
        default=str(domain_processed_dir("D3") / "documents_D3.jsonl"),
        help="Output documents JSONL path",
    )
    args = parser.parse_args()

    md_files = sorted(
        fp for fp in RAW_TECTONICS.rglob("*.md")
        if fp.name != "ingestin_index.md" and not fp.name.startswith("README")
    )
    if not md_files:
        raise SystemExit(f"No markdown files found under {RAW_TECTONICS}")

    documents = []
    chunks = []
    lang_doc_counts: Counter = Counter()

    for doc_idx, fp in enumerate(md_files, start=1):
        doc_id = f"D3-DOC{doc_idx:04d}"
        stem = fp.stem
        folder = fp.parent.name

        with open(fp, encoding="utf-8") as f:
            full_text = f.read()

        sections = split_sections(full_text)
        doc_lang_counts: Counter = Counter()
        chunk_no = 0

        for title, body in sections:
            for part_title, part_body in pack_paragraphs(title, body, args.max_chars):
                text = part_body.strip()
                if not text:
                    continue
                chunk_no += 1
                lang = detect_language(text)
                doc_lang_counts[lang] += 1
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}-CH{chunk_no:04d}",
                        "domain": "D3",
                        "doc_id": doc_id,
                        "text": text,
                        "language": lang,
                        "ocr_quality": "high",
                        "figure_derived": is_figure_derived(text),
                        "section": part_title or None,
                        "source": stem,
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
                "domain": "D3",
                "doc_id": doc_id,
                "title": stem,
                "pages": None,
                "native": True,
                "language": doc_lang,
                "text": full_text,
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
