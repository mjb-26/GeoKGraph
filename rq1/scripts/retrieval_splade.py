"""SPLADE++ learned-sparse retrieval baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from scripts.utils import global_config, read_jsonl, result_path


def run_real(queries_path: Path, index_path: Path, output: Path, k: int) -> None:
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "SPLADE baseline requires `transformers` and `torch`. "
            "Install them with: pip install transformers torch"
        ) from exc

    cfg = global_config()
    model_name = cfg["retrieval"].get("sparse_model", "naver/splade-cocondenser-ensembledistil")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()

    def sparse_encode(texts: List[str]):
        """SPLADE pooling: max over tokens of log(1 + relu(logits)) * attention."""
        batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**batch).logits
        weights = torch.log1p(torch.relu(logits)) * batch["attention_mask"].unsqueeze(-1)
        return weights.max(dim=1).values

    queries = read_jsonl(queries_path)
    chunks = read_jsonl(index_path)
    if not queries or not chunks:
        raise ValueError("Queries or chunks are empty.")

    chunk_ids = [c["chunk_id"] for c in chunks]

    batch_size = 32
    doc_vecs = []
    for i in range(0, len(chunks), batch_size):
        doc_vecs.append(sparse_encode([c.get("text", "") for c in chunks[i : i + batch_size]]))
    doc_mat = torch.cat(doc_vecs)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for q in queries:
            qtext = q.get("query_text") or q.get("concept_label") or q.get("concept_id", "")
            q_vec = sparse_encode([qtext])[0]
            scores = doc_mat @ q_vec

            domain = q.get("domain")
            if domain:
                mask = torch.tensor(
                    [1.0 if c.get("domain") == domain else 0.0 for c in chunks]
                )
                if mask.sum() > 0:
                    scores = scores * mask + (mask - 1.0) * 1e9

            top = torch.topk(scores, k=min(k, len(chunks))).indices.tolist()
            for rank, idx in enumerate(top, start=1):
                f.write(
                    json.dumps(
                        {"query_id": q["query_id"], "chunk_id": chunk_ids[idx], "rank": rank, "method": "SPLADE"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"SPLADE run written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SPLADE++ learned-sparse retrieval baseline.")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--index", default="data/processed/chunks.jsonl")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "run_splade.jsonl")
    queries_path, index_path = Path(args.queries), Path(args.index)

    if not (queries_path.exists() and index_path.exists()):
        raise SystemExit(f"Missing queries or chunk index. Refusing to write a simulated run to {out_path}.")
    run_real(queries_path, index_path, out_path, args.k)


if __name__ == "__main__":
    main()
