"""Per-domain paths for the D1–D3 RQ4 file-based harness."""
from __future__ import annotations

from pathlib import Path

from contextlib import contextmanager

from scripts.utils import REPO_ROOT, data_path, global_config, result_path

DOMAIN_IDS = ("D1", "D2", "D3")

_ASSET_ROOT: Path | None = None


def set_asset_root(path: str | Path | None) -> None:
    """Point processed_dir at an isolated cascade bundle. None restores RQ4 paths."""
    global _ASSET_ROOT
    _ASSET_ROOT = Path(path).resolve() if path else None


def get_asset_root() -> Path | None:
    return _ASSET_ROOT


@contextmanager
def asset_root_context(path: str | Path | None):
    prev = _ASSET_ROOT
    set_asset_root(path)
    try:
        yield
    finally:
        set_asset_root(prev)

PROMPT_NAMES = {
    "D1": "petroleum, oil, and gas (source-rock and basin petroleum systems)",
    "D2": "global Cu-Au (copper-gold) mineral deposits",
    "D3": "fault and basin tectonics",
}

IN_REPO_METHODS = ("llm_only", "rag", "triplerag", "geokgraph")
ALL_TABLE_METHODS = ("llm_only", "rag", "hipporag", "ms_graphrag", "triplerag", "geokgraph")


def require_domain(domain: str) -> str:
    if domain not in DOMAIN_IDS:
        raise ValueError(f"domain must be one of {DOMAIN_IDS}, got {domain!r}")
    return domain


def parse_domains(arg: str) -> list[str]:
    if arg.strip().lower() == "all":
        return list(DOMAIN_IDS)
    return [require_domain(d.strip()) for d in arg.split(",") if d.strip()]


def domain_cfg(domain: str) -> dict:
    return global_config()["domains"][require_domain(domain)]


def display_name(domain: str) -> str:
    return domain_cfg(domain)["name"]


def prompt_name(domain: str) -> str:
    return PROMPT_NAMES[require_domain(domain)]


def processed_dir(domain: str, asset_root: Path | None = None) -> Path:
    root = asset_root if asset_root is not None else _ASSET_ROOT
    if root is not None:
        return Path(root) / require_domain(domain)
    return data_path("processed", require_domain(domain))


def rq1_processed_dir(domain: str) -> Path:
    rel = domain_cfg(domain)["rq1_processed"]
    return (REPO_ROOT / rel).resolve()


def chunks_path(domain: str) -> Path:
    return processed_dir(domain) / f"chunks_{require_domain(domain)}.jsonl"


def documents_path(domain: str) -> Path:
    return processed_dir(domain) / f"documents_{require_domain(domain)}.jsonl"


def embeddings_path(domain: str) -> Path:
    return processed_dir(domain) / f"embeddings_{require_domain(domain)}.parquet"


def ontology_path(domain: str) -> Path:
    return processed_dir(domain) / f"ontology_{require_domain(domain)}.json"


def instance_graph_path(domain: str) -> Path:
    return processed_dir(domain) / f"instance_graph_{require_domain(domain)}.json"


def concept_dictionary_path(domain: str) -> Path:
    return processed_dir(domain) / f"concept_dictionary_{require_domain(domain)}.json"


def concept_embeddings_path(domain: str) -> Path:
    return processed_dir(domain) / f"concept_embeddings_{require_domain(domain)}.parquet"


def triples_path(domain: str) -> Path:
    return processed_dir(domain) / f"universal_triples_{require_domain(domain)}.jsonl"


def triple_embeddings_path(domain: str) -> Path:
    return processed_dir(domain) / f"triple_embeddings_{require_domain(domain)}.parquet"


def prediction_path(domain: str, method: str, tag: str) -> Path:
    path = result_path("runs", f"{require_domain(domain)}_{method}_{tag}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
