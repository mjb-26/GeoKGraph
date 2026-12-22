"""Activate a paper domain (D1, D2, or D3) for the RQ1 experiment suite."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import data_path, domain_gold_dir, domain_processed_dir, global_config  # noqa: E402


def symlink_force(target: Path, link_path: Path) -> bool:
    """Create a relative symlink at link_path pointing to target.
    If target doesn't exist, remove old link and skip."""
    if link_path.is_symlink():
        link_path.unlink()
    elif link_path.exists():
        raise FileExistsError(f"Refusing to replace an existing data file: {link_path}")

    if not target.exists():
        return False

    rel_target = os.path.relpath(target, link_path.parent)
    link_path.symlink_to(rel_target)
    return True


def activate(domain: str) -> None:
    domain = domain.upper()
    valid_domains = list(global_config()["domains"].keys())
    if domain not in valid_domains:
        raise SystemExit(f"Invalid domain: {domain}. Valid domains: {valid_domains}")

    p_dir = domain_processed_dir(domain)
    g_dir = domain_gold_dir(domain)

    if not p_dir.exists():
        p_dir.mkdir(parents=True, exist_ok=True)
    if not g_dir.exists():
        g_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Activating Domain {domain} ===")
    print(f"Processed directory: {p_dir}")
    print(f"Gold directory:      {g_dir}")

    processed_links = [
        ("chunks.jsonl", [f"chunks_{domain}.jsonl", "chunks.jsonl"]),
        ("documents.jsonl", [f"documents_{domain}.jsonl", "documents.jsonl"]),
        ("ontology.json", [f"ontology_{domain}.json", "ontology.json"]),
        ("instance_graph.json", [f"instance_graph_{domain}.json", "instance_graph.json"]),
        (
            "concept_dictionary.json",
            [
                f"concept_dictionary_{domain}_clean.json",
                f"concept_dictionary_{domain}.json",
                "concept_dictionary.json",
            ],
        ),
        ("embeddings.parquet", [f"embeddings_{domain}.parquet", "embeddings.parquet"]),
        ("concept_embeddings.parquet", ["concept_embeddings.parquet", f"concept_embeddings_{domain}.parquet"]),
        ("query_embeddings.parquet", ["query_embeddings.parquet", f"query_embeddings_{domain}.parquet"]),
    ]

    for link_name, candidates in processed_links:
        link_path = data_path("processed", link_name)
        target = None
        for cand in candidates:
            cand_path = p_dir / cand
            if cand_path.exists():
                target = cand_path
                break
        if target:
            symlink_force(target, link_path)
            print(f"  [processed] {link_name:25s} -> {target.relative_to(data_path('processed'))}")
        else:
            if link_path.is_symlink():
                link_path.unlink()
            print(f"  [processed] {link_name:25s} -> (missing in {p_dir.name})")

    queries = [f"queries_{domain}_eval.jsonl"]
    if domain == "D2":
        queries.append("queries_D2_100.jsonl")
    queries.extend([f"queries_{domain}.jsonl", "queries.jsonl"])
    gold_links = [
        ("queries.jsonl", queries),
        ("retrieval_pool.jsonl", [f"retrieval_pool_{domain}.jsonl", "retrieval_pool.jsonl"]),
        ("retrieval.jsonl", [f"retrieval_{domain}_silver.jsonl", f"retrieval_{domain}.jsonl", "retrieval.jsonl"]),
        ("abc.jsonl", [f"abc_{domain}_llm_adj.jsonl", f"abc_{domain}.jsonl", "abc.jsonl"]),
        ("abc_sample.jsonl", [f"abc_sample_{domain}.jsonl", "abc_sample.jsonl"]),
    ]

    for link_name, candidates in gold_links:
        link_path = data_path("gold", link_name)
        target = None
        for cand in candidates:
            cand_path = g_dir / cand
            if cand_path.exists():
                target = cand_path
                break
        if target:
            symlink_force(target, link_path)
            print(f"  [gold]      {link_name:25s} -> {target.relative_to(data_path('gold'))}")
        else:
            if link_path.is_symlink():
                link_path.unlink()
            print(f"  [gold]      {link_name:25s} -> (missing in {g_dir.name})")

    print(f"\nDomain {domain} activation complete.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain",
        default="D2",
        choices=["D1", "D2", "D3", "d1", "d2", "d3"],
        help="Domain ID to activate (D1, D2, D3)",
    )
    args = parser.parse_args()
    activate(args.domain)


if __name__ == "__main__":
    main()
