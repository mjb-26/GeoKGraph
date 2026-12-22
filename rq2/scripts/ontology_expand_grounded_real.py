"""Generate ontology candidates supported by corpus passages."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.domain_paths import (
    DOMAIN_IDS,
    artifact_path,
    chunks_path,
    concept_embeddings_path,
    embeddings_path,
    prompt_name,
)
from scripts.llm_helper import chat, map_concurrent, extract_json_array
from scripts.retrieve_evidence import EvidenceRetriever
from scripts.utils import data_path, read_jsonl, result_path


def system_prompt(domain: str) -> str:
    return (
        f"You are an expert geologist specializing in {prompt_name(domain)}. "
        "You expand a domain ontology using ONLY the provided corpus evidence. "
        "Every artifact you propose MUST cite the chunk_id(s) that support it. "
        "Answer ONLY with a JSON array, no prose."
    )


def load_seed(domain: str) -> dict:
    for rec in read_jsonl(data_path("processed", "ontology_seed.jsonl")):
        if rec.get("domain") == domain:
            return rec
    raise ValueError(f"No seed for {domain}")


def concept_label(c: dict) -> str:
    lab = c.get("label") or c.get("label_zh") or c.get("label_en") or ""
    en = c.get("label_en") or ""
    if en and en not in lab:
        return f"{lab} ({en})"
    return lab


def search_terms(c: dict) -> list[str]:
    terms = []
    if c.get("label_zh"):
        terms.append(c["label_zh"])
    if c.get("label"):
        terms.append(c["label"])
    if c.get("label_en"):
        terms.append(c["label_en"])
    for a in c.get("aliases") or []:
        terms.append(a)
    return [t for t in dict.fromkeys(terms) if len(t) >= 2]


class DenseRetriever:
    """Cosine-similarity retrieval of chunks for concept embeddings.

    Uses precomputed BGE-M3 embeddings (normalized), so retrieval is a matmul.
    """

    def __init__(self, chunk_emb_path: Path, concept_emb_path: Path,
                 chunk_ids: list[str]):
        ce = pd.read_parquet(chunk_emb_path)
        self.chunk_ids = ce["chunk_id"].tolist()
        self.chunk_mat = np.stack(ce["embedding"].to_numpy()).astype(np.float32)
        pe = pd.read_parquet(concept_emb_path)
        self.concept_emb = {r["concept_id"]: np.asarray(r["embedding"], dtype=np.float32)
                            for _, r in pe.iterrows()}
        self._cid_pos = {c: i for i, c in enumerate(self.chunk_ids)}

    def top_chunks(self, concept_id: str, top_k: int = 2, exclude=None):
        emb = self.concept_emb.get(concept_id)
        if emb is None:
            return []
        sims = self.chunk_mat @ emb
        exclude = exclude or set()
        k = min(top_k + len(exclude), len(self.chunk_ids))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        out = []
        for i in idx:
            cid = self.chunk_ids[i]
            if cid in exclude:
                continue
            out.append((cid, float(sims[i])))
            if len(out) >= top_k:
                break
        return out


def prompt_grounded(labels: list[str], evidence: list[dict],
                    n_concepts: int, n_relations: int, n_axioms: int,
                    domain: str) -> str:
    ev_lines = "\n".join(
        f"[{e['chunk_id']}] {e['text'][:400]}" for e in evidence)
    label_list = ", ".join(labels[:40])
    return f"""Existing ontology concepts (sample): {label_list}

Below are evidence chunks from a corpus of {prompt_name(domain)} literature:

{ev_lines}

Using ONLY the evidence above, propose NEW ontology artifacts (not already implied by the sample concepts). Requirements:
- Up to {n_concepts} new CONCEPTS: {{"type":"concept","label_zh":"...","label_en":"...","parent":"<parent concept label>","support":["chunk_id",...]}}
- Up to {n_relations} new RELATIONS: {{"type":"relation","source":"...","target":"...","relation_type":"...","support":["chunk_id",...]}}
- Up to {n_axioms} new AXIOMS (rules): {{"type":"axiom","statement":"...","about":"<concept label>","support":["chunk_id",...]}}
- Every artifact MUST have a non-empty "support" list of chunk_ids from the evidence above.
- Do NOT propose artifacts without evidence support.

Return a single JSON array."""


def to_artifact(item, domain, method, idx):
    t = item.get("type")
    sup = [s for s in (item.get("support") or []) if isinstance(s, str)]
    base = {
        "artifact_id": f"ONT-{domain}-{method[:4].upper()}-{idx:04d}",
        "domain": domain, "method": method,
        "support_chunks": sup,
        "expert_accept": None, "redundant_with": None, "hierarchy_valid": None,
    }
    if t == "concept" and (item.get("label_zh") or item.get("label_en")):
        base.update(artifact_type="concept", label_en=item.get("label_en"),
                    label_zh=item.get("label_zh"),
                    parent_concept=item.get("parent"),
                    source=None, target=None, relation_type=None, statement=None)
        return base
    if t == "relation" and item.get("source") and item.get("target") and item.get("relation_type"):
        base.update(artifact_type="relation", label_en=None, label_zh=None,
                    parent_concept=None, source=item["source"],
                    target=item["target"], relation_type=item["relation_type"],
                    statement=None)
        return base
    if t == "axiom" and item.get("statement"):
        base.update(artifact_type="axiom", label_en=None, label_zh=None,
                    parent_concept=None, source=None, target=None,
                    relation_type=None, statement=item["statement"],
                    about=item.get("about"))
        return base
    return None


def apply_structural_validation(artifacts: list[dict], seed: dict) -> list[dict]:
    """GeoKGraph full: filter redundant, subsumed, and hierarchy-invalid artifacts.

    - Redundancy: label (zh or en) matches an existing seed concept label -> drop,
      record redundant_with. Also dedupe near-identical labels among candidates.
    - Hierarchy: concept whose parent equals itself, or relation is-a that would
      create a 2-cycle (A is-a B and B is-a A both proposed) -> hierarchy_valid=False, drop.
    - Support: already enforced (non-empty support_chunks).
    """
    seed_labels = set()
    for c in seed["concepts"]:
        for t in (c.get("label_zh"), c.get("label_en"), c.get("label")):
            if t:
                seed_labels.add(t.strip().lower())

    kept = []
    seen_labels = set()
    isa_pairs = set()
    for a in artifacts:
        a = dict(a)
        if a["artifact_type"] == "concept":
            lab_zh = (a.get("label_zh") or "").strip().lower()
            lab_en = (a.get("label_en") or "").strip().lower()
            if lab_zh in seed_labels or (lab_en and lab_en in seed_labels):
                continue
            if lab_zh in seen_labels or (lab_en and lab_en in seen_labels):
                continue
            seen_labels.add(lab_zh)
            if lab_en:
                seen_labels.add(lab_en)
            parent = (a.get("parent_concept") or "").strip().lower()
            if parent and parent in (lab_zh, lab_en):
                a["hierarchy_valid"] = False
                continue
            a["hierarchy_valid"] = True
        elif a["artifact_type"] == "relation":
            src = (a.get("source") or "").strip().lower()
            tgt = (a.get("target") or "").strip().lower()
            rt = (a.get("relation_type") or "").strip().lower()
            if rt in {"is-a", "hasSubClass".lower(), "subclassof"}:
                if (tgt, src) in isa_pairs:
                    a["hierarchy_valid"] = False
                    continue
                isa_pairs.add((src, tgt))
                if src == tgt:
                    a["hierarchy_valid"] = False
                    continue
                a["hierarchy_valid"] = True
        kept.append(a)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=DOMAIN_IDS)
    parser.add_argument("--constraints", type=lambda x: x.lower() in {"true","1","yes"}, default=False)
    parser.add_argument("--chunks", default=None,
                        help="Default: data/processed/chunks_DX.jsonl")
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve paths and print the batch plan; do not call the LLM")
    parser.add_argument("--n-concepts", type=int, default=120)
    parser.add_argument("--n-relations", type=int, default=60)
    parser.add_argument("--n-axioms", type=int, default=20)
    parser.add_argument("--concepts-per-batch", type=int, default=30,
                        help="Seed concepts per prompt batch")
    parser.add_argument("--evidence-per-batch", type=int, default=12,
                        help="Max evidence chunks per prompt")
    parser.add_argument("--per-batch-concepts", type=int, default=6)
    parser.add_argument("--per-batch-relations", type=int, default=3)
    parser.add_argument("--per-batch-axioms", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--from-artifacts", default=None,
                        help="Skip LLM; load candidates from an existing artifact jsonl "
                             "(ensures GeoKGraph full uses the SAME grounded candidates "
                             "as the unconstrained ablation).")
    args = parser.parse_args()

    method = "GeoKGraph_full" if args.constraints else "Corpus_grounded_no_constraints"
    seed = load_seed(args.domain)

    if args.from_artifacts:
        # Reuse the exact grounded candidate pool (ablation consistency); no LLM.
        artifacts = [dict(a) for a in read_jsonl(Path(args.from_artifacts))]
        for a in artifacts:
            a["method"] = method
        print(f"Loaded {len(artifacts)} candidates from {args.from_artifacts}")
        if args.constraints:
            artifacts = apply_structural_validation(artifacts, seed)
            print(f"  after constraint validation: {len(artifacts)} artifacts")
        budget = {"concept": args.n_concepts, "relation": args.n_relations, "axiom": args.n_axioms}
        counts = {k: 0 for k in budget}
        final = []
        for a in artifacts:
            t = a["artifact_type"]
            if counts[t] < budget[t]:
                counts[t] += 1
                final.append(a)
        out_path = artifact_path(args.domain, "ontology_geokgraph_full.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for a in final:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
        print(f"Wrote {len(final)} artifacts {counts} to {out_path}")
        return

    chunk_file = Path(args.chunks) if args.chunks else chunks_path(args.domain)
    concepts = seed["concepts"]
    batches = [concepts[i:i+args.concepts_per_batch]
               for i in range(0, len(concepts), args.concepts_per_batch)]
    raw_name = f"raw_{'geokgraph' if args.constraints else 'grounded'}_{args.domain}.jsonl"
    raw_path = artifact_path(args.domain, raw_name)

    if args.dry_run:
        print(f"dry-run domain={args.domain} prompt={prompt_name(args.domain)!r}")
        print(f"  chunks={chunk_file.resolve()} exists={chunk_file.exists()}")
        print(f"  embeddings={embeddings_path(args.domain).resolve()} exists={embeddings_path(args.domain).exists()}")
        print(f"  concept_embeddings={concept_embeddings_path(args.domain).resolve()} exists={concept_embeddings_path(args.domain).exists()}")
        print(f"  seed_concepts={len(concepts)} batches={len(batches)} raw={raw_path}")
        return

    chunks = read_jsonl(chunk_file)
    print(f"{len(chunks)} chunks; seed {len(concepts)} concepts; {len(batches)} batches")
    chunk_text = {c["chunk_id"]: c["text"] for c in chunks}

    retriever = EvidenceRetriever(args.domain)

    def run_batch(idx_batch):
        idx, bconcepts = idx_batch
        labels = [concept_label(c) for c in bconcepts]
        ev_ids, seen_ev = [], set()
        for c in bconcepts:
            for cid, _sim, _src in retriever.for_concept(c["id"], top_k=2):
                if cid not in seen_ev:
                    seen_ev.add(cid)
                    ev_ids.append(cid)
                if len(ev_ids) >= args.evidence_per_batch:
                    break
            if len(ev_ids) >= args.evidence_per_batch:
                break
        evidence = [{"chunk_id": cid, "text": chunk_text[cid]} for cid in ev_ids]
        if not evidence:
            return idx, None
        p = prompt_grounded(labels, evidence, args.per_batch_concepts,
                            args.per_batch_relations, args.per_batch_axioms,
                            args.domain)
        return idx, chat(p, system=system_prompt(args.domain), max_tokens=4096)

    with open(raw_path, "a", encoding="utf-8") as raw:
        for i, res in map_concurrent(run_batch, enumerate(batches), workers=args.workers):
            if isinstance(res, Exception):
                print(f"  batch error: {res}")
                continue
            idx, text = res
            if text is None:
                continue
            raw.write(json.dumps({"batch": idx, "text": text}, ensure_ascii=False) + "\n")
            raw.flush()
            print(f"  batch {idx} done")

    valid_ids = set(chunk_text.keys())
    artifacts, seen, idx = [], set(), 1
    for rec in read_jsonl(raw_path):
        for item in (extract_json_array(rec["text"]) or []):
            a = to_artifact(item, args.domain, method, idx)
            if not a:
                continue
            a["support_chunks"] = [s for s in a["support_chunks"] if s in valid_ids]
            if not a["support_chunks"]:
                continue
            key = (a["artifact_type"], a.get("label_zh"), a.get("label_en"),
                   a.get("source"), a.get("relation_type"), a.get("target"),
                   (a.get("statement") or "")[:150])
            if key in seen:
                continue
            seen.add(key)
            artifacts.append(a)
            idx += 1

    if args.constraints:
        artifacts = apply_structural_validation(artifacts, seed)
        print(f"  after constraint validation: {len(artifacts)} artifacts")

    budget = {"concept": args.n_concepts, "relation": args.n_relations, "axiom": args.n_axioms}
    counts = {k: 0 for k in budget}
    final = []
    for a in artifacts:
        t = a["artifact_type"]
        if counts[t] < budget[t]:
            counts[t] += 1
            final.append(a)

    out_name = ("ontology_geokgraph_full.jsonl" if args.constraints
                else "ontology_corpus_grounded_no_constraints.jsonl")
    out_path = artifact_path(args.domain, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        for a in final:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"Wrote {len(final)} artifacts {counts} to {out_path}")


if __name__ == "__main__":
    main()
