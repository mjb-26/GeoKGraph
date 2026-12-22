"""Combine lexical and semantic candidates without adjudication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from scripts.utils import global_config, result_path


def load_scored(path: Path) -> Dict[str, List[Tuple[str, float]]]:
    """Load predictions as chunk_id -> [(concept, confidence)]."""
    out: Dict[str, List[Tuple[str, float]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            scored = []
            if "scored_concepts" in rec:
                for item in rec["scored_concepts"]:
                    scored.append((item["concept_id"], float(item.get("confidence", 1.0))))
            else:
                # Fallback: bare concept list → confidence 1.0
                for c in rec.get("concepts", []):
                    scored.append((c, 1.0))
            out[rec["chunk_id"]] = scored
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="No-ABC baseline: A∪B pooling.")
    parser.add_argument("--channel_a", default="results/runs/abc_channel_a.jsonl")
    parser.add_argument("--channel_b", default="results/runs/abc_channel_b.jsonl")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = global_config()
    threshold = (
        args.threshold
        if args.threshold is not None
        else cfg["abc"].get("confidence_threshold", 0.65)
    )
    out_path = Path(args.output) if args.output else result_path("runs", "abc_no_abc.jsonl")

    a_path, b_path = Path(args.channel_a), Path(args.channel_b)
    if not a_path.exists() or not b_path.exists():
        raise SystemExit(f"Missing Channel A or B output: {a_path} {b_path}")

    a = load_scored(Path(args.channel_a))
    b = load_scored(Path(args.channel_b))
    chunk_ids = sorted(set(a) | set(b))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk_id in chunk_ids:
            best: Dict[str, float] = {}
            for concept, conf in a.get(chunk_id, []) + b.get(chunk_id, []):
                best[concept] = max(best.get(concept, 0.0), conf)
            keep = sorted(c for c, conf in best.items() if conf >= threshold)
            f.write(
                json.dumps(
                    {
                        "chunk_id": chunk_id,
                        "concepts": keep,
                        "scored_concepts": [
                            {"concept_id": c, "confidence": best[c]} for c in keep
                        ],
                        "variant": "No_ABC",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"No-ABC (A∪B pooling, θ={threshold}) written to {out_path}")


if __name__ == "__main__":
    main()
