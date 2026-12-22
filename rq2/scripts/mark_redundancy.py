"""Mark concept artifacts whose label matches a seed label (exact, lowercased)."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS, artifact_path, seed_json
from scripts.utils import ontology_methods


def seed_labels(domain: str) -> set[str]:
    data = json.loads(seed_json(domain).read_text(encoding="utf-8"))
    labels = set()
    for concept in data.get("concepts") or []:
        for key in ("label", "label_zh", "label_en"):
            text = (concept.get(key) or "").strip().lower()
            if text:
                labels.add(text)
    return labels


def mark_file(path: Path, labels: set[str]) -> int:
    if not path.exists():
        return 0
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = 0
    for rec in recs:
        if rec.get("artifact_type") != "concept":
            continue
        if rec.get("redundant_with"):
            continue
        candidates = [
            (rec.get("label_zh") or "").strip().lower(),
            (rec.get("label_en") or "").strip().lower(),
            (rec.get("label") or "").strip().lower(),
        ]
        hit = next((c for c in candidates if c and c in labels), None)
        if hit:
            rec["redundant_with"] = hit
            n += 1
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    return n


def main() -> None:
    methods = ontology_methods(main_table_only=True)
    for domain in DOMAIN_IDS:
        labels = seed_labels(domain)
        for spec in methods.values():
            path = artifact_path(domain, spec["artifact_file"])
            n = mark_file(path, labels)
            print(f"{domain} {path.name}: marked {n}")


if __name__ == "__main__":
    main()
