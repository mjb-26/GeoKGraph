"""TripleRAG: dense retrieve over triple embeddings, generate from triples only."""
from __future__ import annotations

import time

from scripts.llm_helper import chat
from scripts.qa_common import SYSTEM_QA, format_triples, prediction_record
from scripts.retrieve import HybridRetriever


def answer_one(question: dict, retriever: HybridRetriever, top_k: int = 20, **_kwargs) -> dict:
    t0 = time.time()
    hits = retriever.retrieve_triples(question["question"], k=top_k)
    triple_ids = [h.item_id for h in hits]
    provenance = []
    for h in hits:
        provenance.extend(h.meta.get("provenance_chunks") or [])
    # Citations: triple ids, plus provenance chunk ids when the export has them.
    citations = list(dict.fromkeys(triple_ids + provenance))
    prompt = (
        f"Domain: {question.get('domain', '')}\n"
        f"Question type: {question.get('question_type', '')}\n"
        f"Question: {question['question']}\n\n"
        f"Retrieved knowledge-graph triples:\n{format_triples(hits)}\n\n"
        "Answer the question using only these triples. If they are insufficient, say so."
    )
    err = None
    try:
        answer = chat(prompt, system=SYSTEM_QA)
    except Exception as exc:  # noqa: BLE001
        answer, err = "", f"{type(exc).__name__}: {exc}"
    return prediction_record(
        question,
        method="triplerag",
        answer=answer,
        citations=citations,
        latency_s=time.time() - t0,
        retrieval_trace={"chunks": list(dict.fromkeys(provenance)), "triples": triple_ids, "concepts": []},
        error=err,
    )
