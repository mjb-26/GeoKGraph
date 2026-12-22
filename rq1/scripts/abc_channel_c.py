"""Adjudicate lexical and semantic concept candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from scripts.utils import global_config, result_path


def load_scored(path: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            scores: Dict[str, float] = {}
            if "scored_concepts" in rec:
                for item in rec["scored_concepts"]:
                    scores[item["concept_id"]] = float(item.get("confidence", 1.0))
            else:
                for c in rec.get("concepts", []):
                    scores[c] = 1.0
            out[rec["chunk_id"]] = scores
    return out


def adjudicate_rule_based(
    a_scores: Dict[str, float],
    b_scores: Dict[str, float],
    threshold: float,
) -> List[Tuple[str, float]]:
    """Deterministic adjudicator used until an LLM endpoint is wired.

    Keep:
      - concepts agreed by A and B (intersection), or
      - high-confidence unique hits (conf >= threshold + 0.1)
    Drop low-confidence B-only semantic neighbors.
    """
    keep: Dict[str, float] = {}
    all_concepts = set(a_scores) | set(b_scores)
    for c in all_concepts:
        a = a_scores.get(c, 0.0)
        b = b_scores.get(c, 0.0)
        if a > 0 and b > 0:
            keep[c] = max(a, b)
        elif a >= threshold:
            keep[c] = a
        elif b >= threshold + 0.10:
            keep[c] = b
    return sorted(((c, s) for c, s in keep.items() if s >= threshold), key=lambda x: -x[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="ABC Channel C: adjudication → Full ABC.")
    parser.add_argument("--channel_a", default="results/runs/abc_channel_a.jsonl")
    parser.add_argument("--channel_b", default="results/runs/abc_channel_b.jsonl")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--backend",
        choices=["rule", "llm"],
        default="rule",
        help="Adjudication backend. 'llm' requires a configured endpoint.",
    )
    args = parser.parse_args()

    cfg = global_config()
    threshold = (
        args.threshold
        if args.threshold is not None
        else cfg["abc"].get("confidence_threshold", 0.65)
    )
    out_path = Path(args.output) if args.output else result_path("runs", "abc_full.jsonl")
    legacy_path = result_path("runs", "abc_channel_c.jsonl")

    a_path, b_path = Path(args.channel_a), Path(args.channel_b)
    if not a_path.exists() or not b_path.exists():
        raise SystemExit(f"Missing Channel A or B output. Refusing to write a simulated run to {out_path}.")

    if args.backend == "llm":
        raise NotImplementedError(
            "LLM adjudication backend not wired yet. "
            "Use --backend rule, or implement your LLM call in adjudicate_llm()."
        )

    a = load_scored(a_path)
    b = load_scored(b_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f, open(legacy_path, "w", encoding="utf-8") as fl:
        for chunk_id in sorted(set(a) | set(b)):
            kept = adjudicate_rule_based(a.get(chunk_id, {}), b.get(chunk_id, {}), threshold)
            concepts = [c for c, _ in kept]
            rec = {
                "chunk_id": chunk_id,
                "concepts": concepts,
                "scored_concepts": [{"concept_id": c, "confidence": s} for c, s in kept],
                "variant": "Full_ABC",
            }
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            f.write(line)
            fl.write(line)

    print(f"Full ABC (Channel C adjudication, θ={threshold}) written to {out_path}")


if __name__ == "__main__":
    main()
