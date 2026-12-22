"""Convert D1 petroleum JSONL papers that have no sibling .md into markdown."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PETROLEUM = REPO_ROOT / "data" / "petroleum"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1] / "external_baselines" / "corpus_d1"
)


def jsonl_to_markdown(jsonl_path: Path) -> str:
    parts: list[str] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = (rec.get("text") or "").strip()
            if not text:
                continue
            title = (rec.get("title") or "").strip()
            if title and title not in text[: len(title) + 20]:
                parts.append(f"# {title}\n\n{text}")
            else:
                parts.append(text)
    return "\n\n".join(parts).strip() + "\n"


def papers_needing_md(raw: Path) -> list[Path]:
    jsonls = sorted(raw.rglob("*.jsonl"))
    md_stems = {p.stem for p in raw.rglob("*.md")}
    return [p for p in jsonls if p.stem not in md_stems]


def convert(out_dir: Path, raw: Path = RAW_PETROLEUM) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for src in papers_needing_md(raw):
        body = jsonl_to_markdown(src)
        if not body.strip():
            written.append(
                {
                    "source": str(src.relative_to(raw)),
                    "output": None,
                    "chars": 0,
                    "status": "empty",
                }
            )
            continue
        dest = out_dir / f"{src.stem}.md"
        dest.write_text(body, encoding="utf-8")
        written.append(
            {
                "source": str(src.relative_to(raw)),
                "output": dest.name,
                "chars": len(body),
                "status": "converted",
            }
        )
        print(f"  converted {src.relative_to(raw)} -> {dest.name} ({len(body)} chars)")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="corpus_d1 directory")
    args = ap.parse_args()
    records = convert(Path(args.out))
    print(f"Converted {sum(1 for r in records if r['status'] == 'converted')} JSONL-only papers")


if __name__ == "__main__":
    main()
