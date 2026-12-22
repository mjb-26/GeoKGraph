"""ABC-gated evidence retrieval with dense fallback."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.domain_paths import abc_path, concept_embeddings_path, embeddings_path
from scripts.utils import read_jsonl


class EvidenceRetriever:
    def __init__(self, domain: str):
        self.domain = domain
        abc_index: dict[str, list[str]] = defaultdict(list)
        for rec in read_jsonl(abc_path(domain)):
            for concept_id in rec.get("concepts") or []:
                abc_index[concept_id].append(rec["chunk_id"])
        self.abc_index = dict(abc_index)

        chunk_emb = pd.read_parquet(embeddings_path(domain))
        self.chunk_ids = chunk_emb["chunk_id"].tolist()
        self.chunk_pos = {cid: i for i, cid in enumerate(self.chunk_ids)}
        self.chunk_mat = np.stack(chunk_emb["embedding"].to_numpy()).astype(np.float32)

        concept_emb = pd.read_parquet(concept_embeddings_path(domain))
        self.concept_emb = {
            row["concept_id"]: np.asarray(row["embedding"], dtype=np.float32)
            for _, row in concept_emb.iterrows()
        }

    def for_concept(self, concept_id: str, top_k: int = 2) -> list[tuple[str, float, str]]:
        """Return (chunk_id, score, source) with source in {abc, dense}."""
        emb = self.concept_emb.get(concept_id)
        abc_ids = self.abc_index.get(concept_id) or []
        if abc_ids and emb is not None:
            scored = []
            for cid in abc_ids:
                pos = self.chunk_pos.get(cid)
                if pos is None:
                    continue
                scored.append((cid, float(self.chunk_mat[pos] @ emb), "abc"))
            scored.sort(key=lambda item: -item[1])
            if scored:
                return scored[:top_k]
        if emb is None:
            return []
        sims = self.chunk_mat @ emb
        k = min(top_k, len(self.chunk_ids))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self.chunk_ids[i], float(sims[i]), "dense") for i in idx]
