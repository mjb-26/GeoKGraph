"""Phase 3 gate: ABC retrieval is used when tags exist; dense fallback otherwise."""
from __future__ import annotations

import sys
from collections import defaultdict

from scripts.domain_paths import DOMAIN_IDS, abc_path, chunks_path
from scripts.retrieve_evidence import EvidenceRetriever
from scripts.utils import read_jsonl


def main() -> int:
    errors: list[str] = []
    for domain in DOMAIN_IDS:
        chunk_ids = {rec["chunk_id"] for rec in read_jsonl(chunks_path(domain))}
        tagged: dict[str, int] = defaultdict(int)
        for rec in read_jsonl(abc_path(domain)):
            for cid in rec.get("concepts") or []:
                tagged[cid] += 1
        retriever = EvidenceRetriever(domain)
        if not retriever.abc_index:
            errors.append(f"{domain} ABC index empty")
            continue

        abc_concept = max(tagged, key=tagged.get)
        hits = retriever.for_concept(abc_concept, top_k=3)
        if not hits:
            errors.append(f"{domain} ABC concept {abc_concept} returned no evidence")
        else:
            sources = {src for _, _, src in hits}
            missing = [cid for cid, _, _ in hits if cid not in chunk_ids]
            if missing:
                errors.append(f"{domain} unresolved evidence ids {missing}")
            if "abc" not in sources:
                errors.append(
                    f"{domain} {abc_concept} has {tagged[abc_concept]} ABC tags "
                    f"but retrieval source={sources}"
                )
            print(f"{domain} ABC concept {abc_concept}: {hits}")

        untagged = [cid for cid in retriever.concept_emb if cid not in tagged]
        if untagged:
            dense_hits = retriever.for_concept(untagged[0], top_k=2)
            if not dense_hits:
                errors.append(f"{domain} untagged {untagged[0]} had no dense fallback")
            elif any(src != "dense" for _, _, src in dense_hits):
                errors.append(f"{domain} untagged concept did not use dense fallback")
            else:
                print(f"{domain} dense fallback {untagged[0]}: {dense_hits}")
        else:
            print(f"{domain}: every seed concept has at least one ABC tag")

    if errors:
        print("PHASE 3 FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("PHASE 3 PASS: ABC-gated retrieval with dense fallback")
    return 0


if __name__ == "__main__":
    sys.exit(main())
