"""File-based hybrid retrieval over RQ1 chunks and universal triples."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.domain_paths import (
    chunks_path,
    embeddings_path,
    ontology_path,
    triple_embeddings_path,
    triples_path,
)
from scripts.utils import global_config, read_jsonl

TOKEN_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")

_ENCODER = None


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def resolve_model_name() -> str:
    cfg = global_config()["retrieval"]
    snap = Path(cfg.get("local_snapshot", ""))
    if snap.exists():
        return str(snap)
    return cfg.get("embedding_model") or "BAAI/bge-m3"


def get_encoder():
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer

        name = resolve_model_name()
        print(f"Loading BGE-M3 encoder from {name} (CPU)...")
        _ENCODER = SentenceTransformer(name, device="cpu")
        _ENCODER.max_seq_length = 512
    return _ENCODER


def encode_query(text: str) -> np.ndarray:
    vec = get_encoder().encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0].astype(np.float32)
    n = np.linalg.norm(vec) + 1e-9
    return vec / n


def _as_matrix(series) -> np.ndarray:
    mat = np.asarray(series.tolist(), dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return mat / norms


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokenize(t) for t in texts]
        self.N = len(self.docs) or 1
        df: Counter[str] = Counter()
        for doc in self.docs:
            df.update(set(doc))
        self.idf = {t: math.log((self.N - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}
        self.avgdl = float(np.mean([len(d) for d in self.docs]) or 1.0)
        self.k1 = k1
        self.b = b

    def scores(self, query: str) -> np.ndarray:
        qtoks = tokenize(query)
        out = np.zeros(self.N, dtype=np.float32)
        if not qtoks:
            return out
        for i, doc in enumerate(self.docs):
            if not doc:
                continue
            tf = Counter(doc)
            dl = len(doc)
            s = 0.0
            for t in qtoks:
                if t not in tf:
                    continue
                freq = tf[t]
                idf = self.idf.get(t, 0.0)
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += idf * (freq * (self.k1 + 1) / denom)
            out[i] = s
        return out

    def rank(self, query: str, k: int) -> list[tuple[int, float]]:
        sc = self.scores(query)
        k = min(k, sc.size)
        if k <= 0:
            return []
        order = np.argpartition(-sc, kth=k - 1)[:k]
        order = order[np.argsort(-sc[order])]
        return [(int(i), float(sc[i])) for i in order]


def rrf_fuse(rank_lists: list[list[str]], k: int, rrf_k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranked in rank_lists:
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] += 1.0 / (rrf_k + rank)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


@dataclass
class Hit:
    item_id: str
    score: float
    text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class DomainStore:
    domain: str
    chunks: list[dict]
    chunk_by_id: dict[str, dict]
    chunk_ids: list[str]
    chunk_mat: np.ndarray
    bm25: BM25Index
    ontology_concepts: list[dict]
    triples: list[dict]
    triple_by_id: dict[str, dict]
    triple_ids: list[str]
    triple_mat: np.ndarray | None

    @classmethod
    def load(
        cls,
        domain: str,
        load_triples: bool = True,
        asset_root: str | Path | None = None,
    ) -> "DomainStore":
        from scripts.domain_paths import asset_root_context

        with asset_root_context(asset_root):
            return cls._load_unlocked(domain, load_triples=load_triples)

    @classmethod
    def _load_unlocked(cls, domain: str, load_triples: bool = True) -> "DomainStore":
        chunks = read_jsonl(chunks_path(domain))
        if not chunks:
            raise FileNotFoundError(f"No chunks for {domain}. Run stage_rq1_assets.py first.")
        emb_df = pd.read_parquet(embeddings_path(domain))
        emb_map = {str(r.chunk_id): r.embedding for r in emb_df.itertuples(index=False)}
        # Align matrix to chunk file order; skip chunks missing an embedding.
        kept = [c for c in chunks if c.get("chunk_id") in emb_map]
        chunk_ids = [c["chunk_id"] for c in kept]
        chunk_mat = _as_matrix(pd.Series([emb_map[i] for i in chunk_ids]))
        bm25 = BM25Index([c.get("text", "") for c in kept])

        ont_path = ontology_path(domain)
        if ont_path.exists():
            import json

            ont = json.loads(ont_path.read_text(encoding="utf-8"))
            concepts = ont.get("concepts", ont if isinstance(ont, list) else [])
        else:
            concepts = []

        triples: list[dict] = []
        triple_ids: list[str] = []
        triple_mat = None
        if load_triples and triples_path(domain).exists():
            triples = read_jsonl(triples_path(domain))
            te_path = triple_embeddings_path(domain)
            if te_path.exists() and triples:
                te_df = pd.read_parquet(te_path)
                te_map = {str(r.triple_id): r.embedding for r in te_df.itertuples(index=False)}
                kept_t = [t for t in triples if t.get("triple_id") in te_map]
                triple_ids = [t["triple_id"] for t in kept_t]
                triple_mat = _as_matrix(pd.Series([te_map[i] for i in triple_ids]))
                triples = kept_t

        return cls(
            domain=domain,
            chunks=kept,
            chunk_by_id={c["chunk_id"]: c for c in kept},
            chunk_ids=chunk_ids,
            chunk_mat=chunk_mat,
            bm25=bm25,
            ontology_concepts=concepts,
            triples=triples,
            triple_by_id={t["triple_id"]: t for t in triples},
            triple_ids=triple_ids,
            triple_mat=triple_mat,
        )


class HybridRetriever:
    def __init__(self, store: DomainStore):
        self.store = store
        cfg = global_config()["retrieval"]
        self.pool = int(cfg.get("pool_depth", 50))
        self.rrf_k = int(cfg.get("rrf_k", 60))
        self.default_k = int(cfg.get("top_k_chunks", cfg.get("primary_k", 20)))

    def retrieve_chunks(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or self.default_k
        pool = max(k, self.pool)
        bm25_ranked = [self.store.chunk_ids[i] for i, _ in self.store.bm25.rank(query, pool)]
        qv = encode_query(query)
        dense_scores = self.store.chunk_mat @ qv
        n = min(pool, dense_scores.size)
        order = np.argpartition(-dense_scores, kth=n - 1)[:n]
        order = order[np.argsort(-dense_scores[order])]
        dense_ranked = [self.store.chunk_ids[int(i)] for i in order]
        fused = rrf_fuse([bm25_ranked, dense_ranked], k, rrf_k=self.rrf_k)
        hits = []
        for rank, cid in enumerate(fused, start=1):
            chunk = self.store.chunk_by_id[cid]
            hits.append(Hit(item_id=cid, score=1.0 / rank, text=chunk.get("text", ""), meta=chunk))
        return hits

    def retrieve_triples(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or int(global_config()["retrieval"].get("top_k_triples", 20))
        if self.store.triple_mat is None or not self.store.triple_ids:
            return []
        qv = encode_query(query)
        scores = self.store.triple_mat @ qv
        n = min(k, scores.size)
        order = np.argpartition(-scores, kth=n - 1)[:n]
        order = order[np.argsort(-scores[order])]
        hits = []
        for i in order:
            tid = self.store.triple_ids[int(i)]
            rec = self.store.triple_by_id[tid]
            hits.append(
                Hit(
                    item_id=tid,
                    score=float(scores[int(i)]),
                    text=rec.get("surface") or f"{rec['head']} --{rec['relation']}--> {rec['tail']}",
                    meta=rec,
                )
            )
        return hits

    def match_concepts(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or int(global_config()["retrieval"].get("top_k_concepts", 10))
        q_raw = query
        q_low = query.lower()
        scored: list[tuple[int, dict]] = []
        for c in self.store.ontology_concepts:
            label = (c.get("label") or "").strip()
            aliases = [a for a in (c.get("aliases") or []) if a]
            score = 0
            if label and (label in q_raw or label.lower() in q_low):
                score = max(score, len(label))
            for a in aliases:
                if a in q_raw or a.lower() in q_low:
                    score = max(score, len(a))
            if score:
                scored.append((score, c))
        scored.sort(key=lambda x: -x[0])
        hits = []
        for score, c in scored[:k]:
            cid = str(c.get("id") or c.get("concept_id") or "")
            hits.append(Hit(item_id=cid, score=float(score), text=c.get("label", ""), meta=c))
        return hits
