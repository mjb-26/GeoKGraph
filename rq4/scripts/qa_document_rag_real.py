"""Document RAG: BM25 + dense RRF over RQ1 chunks, then generate."""
from __future__ import annotations

import time

from scripts.llm_helper import chat
from scripts.qa_common import SYSTEM_QA, format_chunks, prediction_record
from scripts.retrieve import HybridRetriever


def answer_one(question: dict, retriever: HybridRetriever, top_k: int = 20, **_kwargs) -> dict:
    t0 = time.time()
    hits = retriever.retrieve_chunks(question["question"], k=top_k)
    citations = [h.item_id for h in hits]
    prompt = (
        f"Domain: {question.get('domain', '')}\n"
        f"Question type: {question.get('question_type', '')}\n"
        f"Question: {question['question']}\n\n"
        f"Retrieved chunks:\n{format_chunks(hits)}\n\n"
        "Answer the question using only these chunks. Mention chunk_ids that support the answer."
    )
    err = None
    try:
        answer = chat(prompt, system=SYSTEM_QA)
    except Exception as exc:  # noqa: BLE001
        answer, err = "", f"{type(exc).__name__}: {exc}"
    return prediction_record(
        question,
        method="rag",
        answer=answer,
        citations=citations,
        latency_s=time.time() - t0,
        retrieval_trace={"chunks": citations, "triples": [], "concepts": []},
        error=err,
    )
