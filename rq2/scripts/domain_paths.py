"""Per-domain paths and prompt names for the D1–D3 campaign."""
from __future__ import annotations

from pathlib import Path

from scripts.utils import REPO_ROOT, data_path, global_config, result_path

DOMAIN_IDS = ("D1", "D2", "D3")

PROMPT_NAMES = {
    "D1": "petroleum, oil, and gas (source-rock and basin petroleum systems)",
    "D2": "global Cu-Au (copper-gold) mineral deposits",
    "D3": "fault and basin tectonics",
}

JUDGE_NAMES = {
    "D1": "petroleum source-rock and basin petroleum-system ontology",
    "D2": "Cu-Au mineral deposit ontology",
    "D3": "fault and basin tectonics ontology",
}

ASKG_LANG = {"en": "en", "zh": "zh-CN", "mixed": "en"}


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


def judge_name(domain: str) -> str:
    return JUDGE_NAMES[require_domain(domain)]


def seed_json(domain: str) -> Path:
    return data_path("gold", "ontology", "seed", f"{require_domain(domain)}_seed.json")


def chunks_path(domain: str) -> Path:
    return data_path("processed", f"chunks_{require_domain(domain)}.jsonl")


def documents_path(domain: str) -> Path:
    return data_path("processed", f"documents_{require_domain(domain)}.jsonl")


def embeddings_path(domain: str) -> Path:
    return data_path("processed", f"embeddings_{require_domain(domain)}.parquet")


def concept_embeddings_path(domain: str) -> Path:
    return data_path("processed", f"concept_embeddings_{require_domain(domain)}.parquet")


def abc_path(domain: str) -> Path:
    return data_path("processed", f"abc_{require_domain(domain)}.jsonl")


def domain_result_dir(domain: str) -> Path:
    path = result_path("runs", require_domain(domain), ".keep")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.parent


def artifact_path(domain: str, filename: str) -> Path:
    return domain_result_dir(domain) / filename


def askg_run_dir(domain: str) -> Path:
    path = REPO_ROOT / "external" / "runs" / "autoschemakg" / require_domain(domain)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ontogen_run_dir(domain: str) -> Path:
    path = REPO_ROOT / "external" / "runs" / "ontogen" / require_domain(domain)
    path.mkdir(parents=True, exist_ok=True)
    return path


def askg_lang(language: str | None) -> str:
    return ASKG_LANG.get(language or "en", "en")
