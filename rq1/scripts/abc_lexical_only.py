"""Lexical-only ABC variant: Channel A alone (string/alias matching)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.abc_no_abc import load_scored
from scripts.utils import global_config, result_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Lexical-only ABC variant (Channel A).")
    parser.add_argument("--channel_a", default="results/runs/abc_channel_a.jsonl")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = global_config()
    threshold = (
        args.threshold
        if args.threshold is not None
        else cfg["abc"].get("channel_a_threshold", 0.65)
    )
    out_path = Path(args.output) if args.output else result_path("runs", "abc_lexical_only.jsonl")

    a_path = Path(args.channel_a)
    if not a_path.exists():
        raise SystemExit(f"Missing Channel A output: {a_path}")

    a = load_scored(a_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk_id in sorted(a):
            best = {c: conf for c, conf in a[chunk_id]}
            keep = sorted(c for c, conf in best.items() if conf >= threshold)
            f.write(
                json.dumps(
                    {
                        "chunk_id": chunk_id,
                        "concepts": keep,
                        "scored_concepts": [
                            {"concept_id": c, "confidence": best[c]} for c in keep
                        ],
                        "variant": "Lexical_Only",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Lexical-only (Channel A, θ={threshold}) written to {out_path}")


if __name__ == "__main__":
    main()
