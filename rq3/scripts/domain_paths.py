"""Per-domain paths and prompt names for the D1–D3 RQ3 campaign."""
from __future__ import annotations

from pathlib import Path

from scripts.utils import REPO_ROOT, data_path, global_config, result_path

DOMAIN_IDS = ("D1", "D2", "D3")

PROMPT_NAMES = {
    "D1": "petroleum, oil, and gas (source-rock and basin petroleum systems)",
    "D2": "global Cu-Au (copper-gold) mineral deposits",
    "D3": "fault and basin tectonics",
}


def require_domain(domain: str) -> str:
    if domain not in DOMAIN_IDS:
        raise ValueError(f"domain must be one of {DOMAIN_IDS}, got {domain!r}")
    return domain


def domain_cfg(domain: str) -> dict:
    return global_config()["domains"][require_domain(domain)]


def display_name(domain: str) -> str:
    return domain_cfg(domain)["name"]


def prompt_name(domain: str) -> str:
    return PROMPT_NAMES[require_domain(domain)]


def chunks_path(domain: str) -> Path:
    return data_path("processed", f"chunks_{require_domain(domain)}.jsonl")


def documents_path(domain: str) -> Path:
    return data_path("processed", f"documents_{require_domain(domain)}.jsonl")


def embeddings_path(domain: str) -> Path:
    return data_path("processed", f"embeddings_{require_domain(domain)}.parquet")


def concept_embeddings_path(domain: str) -> Path:
    return data_path("processed", f"concept_embeddings_{require_domain(domain)}.parquet")


def ontology_path(domain: str) -> Path:
    return data_path("processed", f"ontology_{require_domain(domain)}.json")


def schema_attributes_path(domain: str) -> Path:
    return data_path("processed", f"schema_attributes_{require_domain(domain)}.json")


def schema_relations_path(domain: str) -> Path:
    return data_path("processed", f"schema_relations_{require_domain(domain)}.json")


def expert_gold_path(domain: str) -> Path:
    return data_path("gold", "instance", f"{require_domain(domain)}.jsonl")


def domain_result_dir(domain: str) -> Path:
    path = result_path("runs", require_domain(domain), ".keep")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.parent


def domain_raw_dir(domain: str) -> Path:
    path = domain_result_dir(domain) / "raw"
    path.mkdir(parents=True, exist_ok=True)
    return path


def extract_path(domain: str, mode: str) -> Path:
    return domain_result_dir(domain) / f"extract_{mode}.jsonl"


def raw_path(domain: str, mode: str) -> Path:
    return domain_raw_dir(domain) / f"{mode}.jsonl"


def metrics_path(domain: str) -> Path:
    return domain_result_dir(domain) / f"instance_metrics_{require_domain(domain)}.csv"


def rq1_processed_dir(domain: str) -> Path:
    rel = domain_cfg(domain)["rq1_processed"]
    return (REPO_ROOT / rel).resolve()
