"""Shared cross-encoder reranker for HybridRerank and GeoKGraph."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_RERANKER = REPO_ROOT / "models" / "bge-reranker-v2-m3"
HF_CACHE_RERANKER = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-reranker-v2-m3"
)


def _looks_like_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    has_tok = (path / "tokenizer.json").is_file() or (path / "sentencepiece.bpe.model").is_file()
    has_w = False
    for name in ("model.safetensors", "pytorch_model.bin"):
        p = path / name
        if p.is_file() and p.stat().st_size > 10_000_000:
            has_w = True
            break
    return has_tok and has_w


def resolve_reranker_path(model_name: str) -> str:
    """Prefer a local directory so FlagReranker never hits huggingface.co."""
    given = Path(model_name)
    if _looks_like_checkpoint(given):
        return str(given.resolve())
    if _looks_like_checkpoint(LOCAL_RERANKER):
        return str(LOCAL_RERANKER)
    if HF_CACHE_RERANKER.is_dir():
        snaps = sorted((HF_CACHE_RERANKER / "snapshots").glob("*"), reverse=True)
        for snap in snaps:
            if _looks_like_checkpoint(snap):
                return str(snap)
    return model_name


def load_reranker(model_name: str, require: bool = False) -> Optional[Any]:
    """Load FlagEmbedding FlagReranker, or None if the library is unavailable."""
    resolved = resolve_reranker_path(model_name)
    local = Path(resolved).is_dir()
    if local:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from FlagEmbedding import FlagReranker

        print(f"Loading reranker from {resolved}")
        return FlagReranker(resolved, use_fp16=True)
    except ImportError:
        msg = (
            "FlagEmbedding is not installed; cannot load cross-encoder "
            f"{model_name!r}. Install it for paper numbers: pip install FlagEmbedding"
        )
        if require:
            raise RuntimeError(msg) from None
        print("WARNING: " + msg)
        return None
    except Exception as e:
        hint = (
            f"Failed to load reranker from {resolved!r}: {type(e).__name__}: {e}. "
            "If huggingface.co is blocked, run: python3 scripts/download_reranker.py"
        )
        if require:
            raise RuntimeError(hint) from e
        print("WARNING: " + hint)
        return None


def rerank_candidates(
    query_text: str,
    candidate_ids: Sequence[str],
    text_by_id: Mapping[str, str],
    depth: int,
    reranker: Optional[Any] = None,
) -> List[str]:
    """Rerank up to `depth` candidates; return ids in descending score order."""
    cand = list(candidate_ids)[:depth]
    if reranker is None or not cand:
        return cand
    pairs = [(query_text, text_by_id.get(cid, "")) for cid in cand]
    scores = reranker.compute_score(pairs, normalize=True)
    if isinstance(scores, float):
        scores = [scores]
    order = sorted(range(len(cand)), key=lambda i: -scores[i])
    return [cand[i] for i in order]
