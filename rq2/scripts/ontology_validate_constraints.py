"""Apply structural constraint validation to an expanded ontology."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from scripts.utils import result_path


def load_artifacts(path: Path) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def detect_cycles(edges: List[tuple[str, str]]) -> Set[str]:
    """Return node ids involved in any directed cycle."""
    graph: Dict[str, List[str]] = defaultdict(list)
    nodes: Set[str] = set()
    for src, tgt in edges:
        graph[src].append(tgt)
        nodes.add(src)
        nodes.add(tgt)

    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in nodes}
    in_cycle: Set[str] = set()

    def dfs(node: str, stack: List[str]) -> None:
        color[node] = GRAY
        stack.append(node)
        for nxt in graph.get(node, []):
            if color.get(nxt, WHITE) == GRAY:
                idx = stack.index(nxt)
                in_cycle.update(stack[idx:])
            elif color.get(nxt, WHITE) == WHITE:
                dfs(nxt, stack)
        stack.pop()
        color[node] = BLACK

    for node in nodes:
        if color[node] == WHITE:
            dfs(node, [])
    return in_cycle


def validate(artifacts: List[Dict]) -> List[Dict]:
    """Return validated artifacts with redundant_with / hierarchy_valid set."""
    if not artifacts:
        return []

    edges_by_domain: Dict[str, List[tuple[str, str]]] = defaultdict(list)
    concept_ids_by_domain: Dict[str, Set[str]] = defaultdict(set)
    seen_labels: Dict[str, Set[str]] = defaultdict(set)

    for art in artifacts:
        domain = art.get("domain", "unknown")
        if art.get("artifact_type") == "relation" and art.get("relation_type") == "is-a":
            edges_by_domain[domain].append((art.get("source", ""), art.get("target", "")))
        if art.get("artifact_type") == "concept" and art.get("id"):
            concept_ids_by_domain[domain].add(art["id"])

    cycles_by_domain = {d: detect_cycles(e) for d, e in edges_by_domain.items()}

    validated = []
    for art in artifacts:
        domain = art.get("domain", "unknown")
        art = dict(art)

        label = art.get("label_en", "")
        if label and label in seen_labels[domain]:
            art["redundant_with"] = label
        seen_labels[domain].add(label)

        # Hierarchy validity: is-a relation whose source is in a cycle is invalid.
        if art.get("artifact_type") == "relation" and art.get("relation_type") == "is-a":
            art["hierarchy_valid"] = art.get("source", "") not in cycles_by_domain.get(domain, set())

        art["validated"] = True
        validated.append(art)

    return validated


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate ontology constraints.")
    parser.add_argument("--input", required=True, help="Artifact .jsonl file to validate")
    parser.add_argument("--output", required=True, help="Output artifact .jsonl file")
    args = parser.parse_args()

    artifacts = load_artifacts(Path(args.input))
    validated = validate(artifacts)

    out_path = result_path("runs", Path(args.output).name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for art in validated:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")

    n_redundant = sum(1 for a in validated if a.get("redundant_with") is not None)
    n_invalid = sum(1 for a in validated if not a.get("hierarchy_valid", True))
    print(f"Validated ontology written to {out_path}")
    print(f"  artifacts: {len(validated)}")
    print(f"  redundant: {n_redundant}")
    print(f"  hierarchy invalid: {n_invalid}")


if __name__ == "__main__":
    main()
