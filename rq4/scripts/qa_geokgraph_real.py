"""GeoKGraph hybrid: chunks + triples + ontology concepts in one prompt."""
from __future__ import annotations

import hashlib
import time

from scripts.llm_helper import chat
from scripts.qa_common import SYSTEM_QA, format_chunks, format_concepts, format_triples, prediction_record
from scripts.retrieve import HybridRetriever


def _evidence_items(hits, max_chars: int = 1200) -> list[dict]:
    items = []
    for h in hits:
        text = (h.text or "")[:max_chars]
        digest = hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:12]
        items.append({"id": h.item_id, "text": text, "sha1": digest})
    return items


def answer_one(question: dict, retriever: HybridRetriever, top_k: int = 20, **_kwargs) -> dict:
    t0 = time.time()
    qtext = question["question"]
    chunk_hits = retriever.retrieve_chunks(qtext, k=top_k)
    triple_hits = retriever.retrieve_triples(qtext, k=top_k)
    concept_hits = retriever.match_concepts(qtext)
    chunk_ids = [h.item_id for h in chunk_hits]
    triple_ids = [h.item_id for h in triple_hits]
    concept_ids = [h.item_id for h in concept_hits if h.item_id]
    prompt = (
        f"Domain: {question.get('domain', '')}\n"
        f"Question type: {question.get('question_type', '')}\n"
        f"Question: {qtext}\n\n"
        f"Ontology concepts matching the question:\n{format_concepts(concept_hits)}\n\n"
        f"Knowledge-graph triples:\n{format_triples(triple_hits)}\n\n"
        f"Document chunks:\n{format_chunks(chunk_hits)}\n\n"
        "Answer using the three channels above. Prefer document chunks for factual claims. "
        "Cite supporting chunk_ids."
    )
    err = None
    try:
        answer = chat(prompt, system=SYSTEM_QA)
    except Exception as exc:  # noqa: BLE001
        answer, err = "", f"{type(exc).__name__}: {exc}"
    return prediction_record(
        question,
        method="geokgraph",
        answer=answer,
        citations=chunk_ids,
        latency_s=time.time() - t0,
        retrieval_trace={
            "chunks": chunk_ids,
            "triples": triple_ids,
            "concepts": concept_ids,
            "chunk_evidence": _evidence_items(chunk_hits),
            "triple_evidence": _evidence_items(triple_hits, max_chars=400),
        },
        error=err,
    )
