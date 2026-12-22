"""LLM-only QA: question → DeepSeek, empty citations."""
from __future__ import annotations

import time

from scripts.llm_helper import chat
from scripts.qa_common import SYSTEM_LLM_ONLY, prediction_record


def answer_one(question: dict, **_kwargs) -> dict:
    prompt = (
        f"Domain: {question.get('domain', '')}\n"
        f"Question type: {question.get('question_type', '')}\n"
        f"Question: {question['question']}\n\n"
        "Write a short answer."
    )
    t0 = time.time()
    err = None
    try:
        answer = chat(prompt, system=SYSTEM_LLM_ONLY)
    except Exception as exc:  # noqa: BLE001
        answer, err = "", f"{type(exc).__name__}: {exc}"
    return prediction_record(
        question,
        method="llm_only",
        answer=answer,
        citations=[],
        latency_s=time.time() - t0,
        retrieval_trace={"chunks": [], "triples": [], "concepts": []},
        error=err,
    )
