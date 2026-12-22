"""Run OntoGen taxonomy construction on one RQ2 domain."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

from scripts.domain_paths import (
    DOMAIN_IDS,
    documents_path,
    ontogen_run_dir,
    seed_json,
)
from scripts.utils import read_jsonl

RQ2 = Path(__file__).resolve().parents[1]
ONTOGEN_SRC = RQ2 / "external" / "ontogen" / "src" / "OntoGen"


def openrouter_query(model, prompt, **kwargs) -> str:
    from openai import OpenAI

    client = OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=os.environ["LLM_API_KEY"],
    )
    options = dict(kwargs.get("options", {}) or {})
    options.pop("num_ctx", None)
    options.setdefault("temperature", 0.0)
    options.setdefault("max_tokens", 2048)
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        **options,
    )
    return completion.choices[0].message.content


def regex_sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。！？])\s+", text)
    return [p for p in parts if p.strip()]


def sample_english_docs(domain: str, n_docs: int, max_chars: int, seed: int) -> list[Path]:
    run_dir = ontogen_run_dir(domain)
    txt_dir = run_dir / "txts"
    txt_dir.mkdir(parents=True, exist_ok=True)
    docs = [rec for rec in read_jsonl(documents_path(domain))
            if rec.get("language") == "en" and rec.get("text")]
    rng = random.Random(seed)
    sample = rng.sample(docs, min(n_docs, len(docs)))
    paths = []
    for doc in sample:
        path = txt_dir / f"{doc['doc_id']}.txt"
        path.write_text(doc["text"][:max_chars], encoding="utf-8")
        paths.append(path)
    return paths


def write_category_seed(domain: str, run_dir: Path) -> Path:
    seed = json.loads(seed_json(domain).read_text(encoding="utf-8"))
    top = [c for c in seed["concepts"] if (c.get("depth") or 99) <= 1]
    cats = [c.get("label_en") or c.get("label") for c in top if c.get("label_en") or c.get("label")]
    if not cats:
        cats = [c["label"] for c in seed["concepts"][:12]]
    seed_file = run_dir / "category_seed.txt"
    seed_file.write_text(
        "".join(f"Main Category: {c}\n" for c in cats[:12]),
        encoding="utf-8",
    )
    return seed_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=DOMAIN_IDS)
    parser.add_argument("--n-docs", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_dir = ontogen_run_dir(args.domain)
    txt_files = sample_english_docs(args.domain, args.n_docs, args.max_chars, args.seed)
    seed_file = write_category_seed(args.domain, run_dir)
    print(f"OntoGen {args.domain}: {len(txt_files)} EN docs, seed={seed_file}")
    if args.dry_run:
        print(f"dry-run OntoGen domain={args.domain} run_dir={run_dir}")
        return

    sys.path.insert(0, str(ONTOGEN_SRC))
    sys.path.insert(0, str(ONTOGEN_SRC / "termo"))
    import utils as ontogen_utils
    from termo import Termo
    import generate_taxonomy as gt

    Termo.split_text_into_lines = lambda self, text: regex_sentence_split(text)
    Termo.query_ollama = lambda self, m, pr, **kw: openrouter_query(m, pr, **kw)

    if not os.environ.get("OPENAI_API_KEY") and os.environ.get("LLM_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["LLM_API_KEY"]
    model = os.getenv("LLM_MODEL", "deepseek/deepseek-v3.2")
    for path in txt_files:
        terms_csv = path.parent / (path.stem + ".terms.csv")
        acron_csv = path.parent / (path.stem + ".acronyms.csv")
        if not terms_csv.exists():
            termo = Termo(path.read_text(encoding="utf-8"))
            termo.query_fn = lambda m, pr, **kw: openrouter_query(m, pr, **kw)
            terms = termo.extract_terms(model=model, max_length_split=4000)
            ontogen_utils.write_tuples_list_to_csv(terms_csv, terms)
            print(f"  {path.stem}: {len(terms)} terms")
        if not acron_csv.exists():
            acron_csv.write_text("", encoding="utf-8")

    os.chdir(run_dir)
    gt.generate_taxonomy(
        str(run_dir / "txts"),
        str(seed_file),
        [str(p) for p in txt_files],
        model,
        {"temperature": 0.0},
        num_iterations=1,
        prompt_include_path=True,
        backend="oai",
        base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    )
    print(f"OntoGen taxonomy done -> {run_dir}")


if __name__ == "__main__":
    main()
