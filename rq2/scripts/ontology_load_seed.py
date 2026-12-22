"""Load expert seed ontologies into data/processed/ontology_seed.jsonl."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.utils import data_path, global_config, read_jsonl

STUB_IDS = {"C0001", "C0002"}
EXPECTED_COUNTS = {
    "D1": (217, 351),
    "D2": (867, 977),
    "D3": (149, 2211),
}


def load_seed_sources(input_path: Path) -> dict:
    """Load seed ontologies from a directory or single file.

    Expected formats:
      - One JSON/JSONL file per domain with keys: domain, concepts, relations.
      - A single JSONL file where each line is one domain's seed ontology.
    """
    seeds: dict = {}
    if not input_path.exists():
        return seeds

    records = []
    if input_path.is_dir():
        for file in sorted(input_path.glob("*.json*")):
            if file.suffix == ".jsonl":
                records.extend(read_jsonl(file))
            else:
                with open(file, "r", encoding="utf-8") as f:
                    records.append(json.load(f))
    else:
        if input_path.suffix == ".jsonl":
            records.extend(read_jsonl(input_path))
        else:
            with open(input_path, "r", encoding="utf-8") as f:
                records.append(json.load(f))

    for rec in records:
        domain = rec.get("domain")
        if domain:
            seeds[domain] = rec
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="Load expert seed ontology.")
    parser.add_argument(
        "--input",
        default="data/gold/ontology/seed",
        help="Directory or file containing seed ontologies",
    )
    parser.add_argument("--output", default="data/processed/ontology_seed.jsonl")
    args = parser.parse_args()

    cfg = global_config()
    out_path = data_path("processed", Path(args.output).name)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seeds = load_seed_sources(Path(args.input))
    errors: list[str] = []

    with open(out_path, "w", encoding="utf-8") as f:
        for domain_id in cfg["domains"]:
            seed = seeds.get(domain_id)
            if seed is None:
                errors.append(f"{domain_id}: no seed file under {args.input}")
                continue
            n_c = len(seed.get("concepts") or [])
            n_r = len(seed.get("relations") or [])
            ids = {c.get("id") for c in seed.get("concepts") or []}
            expected = EXPECTED_COUNTS.get(domain_id)
            if ids <= STUB_IDS or n_c <= 2:
                errors.append(f"{domain_id}: stub seed ({n_c} concepts)")
            if expected and (n_c, n_r) != expected:
                errors.append(
                    f"{domain_id}: counts {n_c}/{n_r} != {expected[0]}/{expected[1]}"
                )
            f.write(json.dumps(seed, ensure_ascii=False) + "\n")
            print(f"  {domain_id}: {n_c} concepts / {n_r} relations")

    if errors:
        out_path.unlink(missing_ok=True)
        raise SystemExit("Seed load failed:\n  " + "\n  ".join(errors))

    print(f"Seed ontology written to {out_path}")


if __name__ == "__main__":
    main()
