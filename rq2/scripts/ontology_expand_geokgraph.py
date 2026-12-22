"""GeoKGraph full method: Valid() over the grounded unconstrained pool.

No second LLM pass. This is the Phase 4 constructor entry point.
"""
from __future__ import annotations

import argparse

from scripts.domain_paths import DOMAIN_IDS, artifact_path
from scripts.ontology_expand_grounded_real import main as grounded_main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=DOMAIN_IDS)
    parser.add_argument(
        "--from-artifacts",
        default=None,
        help="Default: results/runs/DX/ontology_corpus_grounded_no_constraints.jsonl",
    )
    args, rest = parser.parse_known_args()
    source = args.from_artifacts or str(
        artifact_path(args.domain, "ontology_corpus_grounded_no_constraints.jsonl")
    )
    import sys

    sys.argv = [
        "ontology_expand_grounded_real.py",
        "--domain",
        args.domain,
        "--constraints",
        "true",
        "--from-artifacts",
        source,
        *rest,
    ]
    grounded_main()


if __name__ == "__main__":
    main()
