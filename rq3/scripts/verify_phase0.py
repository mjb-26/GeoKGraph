"""Phase 0 gate: D1–D3 identity, 7-row main table, cite-only extras."""
from __future__ import annotations

import json
import sys

from scripts.utils import global_config, instance_methods, load_config, result_path

EXPECTED_DOMAINS = {
    "D1": "Petroleum",
    "D2": "Cu-Au",
    "D3": "Tectonics",
}
MAIN_TABLE = {
    "EDC",
    "Unconstrained",
    "Full_ontology_single_prompt",
    "Ontology_sharding_only",
    "Sharding_plus_generation_constraints",
    "Sharding_plus_posthoc_validation",
    "GeoKGraph_full",
}
CITE_ONLY = {"KGGen", "GoLLIE", "Wikontic"}


def main() -> int:
    cfg = global_config()
    methods = instance_methods()
    errors: list[str] = []

    domains = cfg.get("domains") or {}
    if set(domains) != set(EXPECTED_DOMAINS):
        errors.append(f"domains {sorted(domains)} != {sorted(EXPECTED_DOMAINS)}")
    for did, needle in EXPECTED_DOMAINS.items():
        name = (domains.get(did) or {}).get("name", "")
        if needle.lower() not in name.lower() and needle not in name:
            errors.append(f"{did} name {name!r} missing {needle!r}")

    if cfg.get("retrieval", {}).get("embedding_dim") != 1024:
        errors.append(f"embedding_dim {cfg.get('retrieval', {}).get('embedding_dim')} != 1024")

    main_keys = {k for k, spec in methods.items() if spec.get("in_main_table", True)}
    if main_keys != MAIN_TABLE:
        errors.append(f"main table {sorted(main_keys)} != {sorted(MAIN_TABLE)}")

    for key in CITE_ONLY:
        spec = methods.get(key) or {}
        if spec.get("in_main_table", True) or spec.get("runnable", True):
            errors.append(f"{key} must be in_main_table=false and runnable=false")

    if "D4" in domains:
        errors.append("D4 must not appear")

    baselines = load_config("baselines")
    if set(baselines.get("fairness", {}).get("domains") or []) != set(EXPECTED_DOMAINS):
        errors.append("baselines.yaml fairness.domains must be D1–D3")

    report = {
        "domains": {k: v.get("name") for k, v in domains.items()},
        "main_table": sorted(main_keys),
        "cite_only": sorted(CITE_ONLY),
        "embedding_dim": cfg.get("retrieval", {}).get("embedding_dim"),
        "seed": cfg.get("project", {}).get("seed"),
    }
    out = result_path("manifest", "phase0_identity.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        print("PHASE 0 FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"PHASE 0 PASS -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
