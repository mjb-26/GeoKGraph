"""Run AutoSchemaKG (atlas-rag) on one RQ2 domain."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS, askg_lang, askg_run_dir, chunks_path
from scripts.utils import read_jsonl


def prepare_input(domain: str, n_chunks: int, seed: int) -> Path:
    chunks = read_jsonl(chunks_path(domain))
    rng = random.Random(seed)
    ranked = sorted(
        chunks,
        key=lambda rec: (0 if rec.get("language") == "en" else 1, rec["chunk_id"]),
    )
    en = [c for c in ranked if c.get("language") == "en"]
    rest = [c for c in ranked if c.get("language") != "en"]
    pool = en + rest
    if len(pool) > n_chunks:
        preferred = en if len(en) >= n_chunks else pool
        sample = rng.sample(preferred[: max(n_chunks, len(preferred))], min(n_chunks, len(preferred)))
        if len(sample) < n_chunks:
            extra = [c for c in pool if c not in sample]
            sample.extend(rng.sample(extra, n_chunks - len(sample)))
    else:
        sample = pool
    records = [
        {
            "id": rec["chunk_id"],
            "text": rec["text"],
            "metadata": {"lang": askg_lang(rec.get("language"))},
        }
        for rec in sample
    ]
    run_dir = askg_run_dir(domain)
    in_dir = run_dir / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    out = in_dir / f"{domain.lower()}_pilot.json"
    out.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    langs = {}
    for rec in records:
        langs[rec["metadata"]["lang"]] = langs.get(rec["metadata"]["lang"], 0) + 1
    print(f"Wrote {len(records)} chunks {langs} -> {out}")
    return out


def run_extraction(domain: str, input_path: Path) -> None:
    from openai import OpenAI
    from atlas_rag.kg_construction.triple_extraction import KnowledgeGraphExtractor
    from atlas_rag.kg_construction.triple_config import ProcessingConfig
    from atlas_rag.llm_generator import LLMGenerator, GenerationConfig

    run_dir = askg_run_dir(domain)
    client = OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=os.environ["LLM_API_KEY"],
    )
    model_name = os.getenv("LLM_MODEL", "deepseek/deepseek-v3.2")
    generator = LLMGenerator(
        client,
        model_name=model_name,
        max_workers=8,
        default_config=GenerationConfig(temperature=0.0, max_tokens=4096),
    )
    config = ProcessingConfig(
        model_path=model_name.split("/")[-1],
        data_directory=str(input_path.parent),
        filename_pattern=input_path.stem,
        batch_size_triple=4,
        batch_size_concept=16,
        output_directory=str(run_dir / "output"),
        record=False,
        max_new_tokens=4096,
        benchmark=False,
        allow_empty=True,
        max_workers=8,
        include_concept=True,
    )
    extractor = KnowledgeGraphExtractor(model=generator, config=config)
    extractor.run_extraction()
    extractor.convert_json_to_csv()
    extractor.generate_concept_csv_temp(language="en")
    extractor.create_concept_csv()
    print(f"AutoSchemaKG {domain} done -> {run_dir / 'output'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=DOMAIN_IDS)
    parser.add_argument("--n-chunks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    input_path = prepare_input(args.domain, args.n_chunks, args.seed)
    if args.dry_run:
        print(f"dry-run AutoSchemaKG domain={args.domain} input={input_path}")
        return
    run_extraction(args.domain, input_path)


if __name__ == "__main__":
    main()
