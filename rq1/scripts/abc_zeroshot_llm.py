"""Zero-shot LLM tagging baseline: unconstrained concept assignment."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List

from scripts.utils import global_config, read_jsonl, result_path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

MAX_CONCEPTS_IN_PROMPT = 400


def load_concepts(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        onto = json.load(f)
    return onto.get("concepts", [])


def build_prompt(chunk_text: str, concepts: List[Dict]) -> str:
    lines = [f"- {c['id']}: {c.get('label', c['id'])}" for c in concepts[:MAX_CONCEPTS_IN_PROMPT]]
    concept_block = "\n".join(lines)
    return (
        "You are a geoscience domain annotator. Below is a list of ontology "
        "concepts (ID: label) and a text chunk from a geoscience document. "
        "Return ONLY a JSON array of the concept IDs that are explicitly "
        "described or discussed in the chunk. Return [] if none apply.\n\n"
        f"CONCEPTS:\n{concept_block}\n\n"
        f"CHUNK:\n{chunk_text[:4000]}\n\n"
        "ANSWER (JSON array of concept IDs only):"
    )


def parse_answer(text: str, valid_ids: set) -> List[str]:
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [str(c) for c in items if str(c) in valid_ids]


def run_real(chunks_path: Path, ontology_path: Path, output: Path, max_chunks: int | None = None) -> None:
    from scripts.llm_helper import chat

    cfg = global_config()
    llm_cfg = cfg["abc"].get("llm", {})
    preferred = os.environ.get(llm_cfg.get("model_env", "LLM_MODEL"), llm_cfg.get("default_model", "deepseek/deepseek-v3.2"))
    fallback = os.environ.get("LLM_FALLBACK_MODEL", "minimax/minimax-m3:free")
    model = preferred
    print(f"ZeroShot_LLM preferred={preferred} fallback={fallback}")

    concepts = load_concepts(ontology_path)
    valid_ids = {c["id"] for c in concepts}
    chunks = read_jsonl(chunks_path)
    if max_chunks is not None and max_chunks > 0 and len(chunks) > max_chunks:
        step = max(1, len(chunks) // max_chunks)
        chunks = chunks[::step][:max_chunks]
        print(f"ZeroShot_LLM: sampling {len(chunks)} chunks (pilot, not gold) model={model}")

    output.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_fail = 0
    with open(output, "w", encoding="utf-8") as f:
        for chunk in chunks:
            prompt = build_prompt(chunk.get("text", ""), concepts)
            try:
                answer = chat(prompt, max_tokens=256, retries=3, model=model)
                concepts_out = parse_answer(answer, valid_ids)
                n_ok += 1
            except Exception as e:
                msg = str(e)
                if "429" in msg and model != fallback:
                    print(f"Switching {model} → {fallback} after upstream 429")
                    model = fallback
                    try:
                        answer = chat(prompt, max_tokens=256, retries=3, model=model)
                        concepts_out = parse_answer(answer, valid_ids)
                        n_ok += 1
                    except Exception as e2:
                        n_fail += 1
                        print(f"  skip {chunk.get('chunk_id')}: {type(e2).__name__}: {e2}")
                        if n_fail >= 3 and n_ok == 0:
                            print("ZeroShot_LLM: 3 consecutive failures; aborting this domain.")
                            break
                        continue
                else:
                    n_fail += 1
                    print(f"  skip {chunk.get('chunk_id')}: {type(e).__name__}: {e}")
                    if n_fail >= 3 and n_ok == 0:
                        print("ZeroShot_LLM: 3 consecutive failures; aborting this domain.")
                        break
                    continue
            f.write(
                json.dumps(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "concepts": concepts_out,
                        "scored_concepts": [
                            {"concept_id": c, "confidence": 1.0} for c in concepts_out
                        ],
                        "variant": "ZeroShot_LLM",
                        "llm_model": model,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
    print(f"Zero-shot LLM tagging written to {output} (ok={n_ok} fail={n_fail} model={model})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot LLM tagging baseline.")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--ontology", default="data/processed/ontology.json")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=40,
        help="Subsample size. Ignored when --all-chunks is set.",
    )
    parser.add_argument(
        "--all-chunks",
        action="store_true",
        help="Score every row in --chunks (use for the 40×3 ABC gold sample).",
    )
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "abc_zeroshot_llm.jsonl")
    chunks_path = Path(args.chunks)
    ontology_path = Path(args.ontology)

    if not (chunks_path.exists() and ontology_path.exists()):
        raise SystemExit(f"Missing chunks or ontology. Refusing to write a simulated run to {out_path}.")
    max_chunks = None if args.all_chunks else args.max_chunks
    run_real(chunks_path, ontology_path, out_path, max_chunks=max_chunks)


if __name__ == "__main__":
    main()
