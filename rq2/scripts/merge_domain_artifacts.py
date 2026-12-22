"""Merge per-domain JSONLs into canonical results/runs/ontology_*.jsonl."""
from __future__ import annotations

from scripts.domain_paths import DOMAIN_IDS, artifact_path
from scripts.utils import ontology_methods, result_path


def main() -> None:
    methods = ontology_methods(main_table_only=True)
    for spec in methods.values():
        filename = spec["artifact_file"]
        rows = []
        for domain in DOMAIN_IDS:
            path = artifact_path(domain, filename)
            if not path.exists():
                print(f"  missing {path}")
                continue
            rows.extend(path.read_text(encoding="utf-8").splitlines())
        out = result_path("runs", filename)
        out.write_text("".join(line + "\n" for line in rows if line.strip()), encoding="utf-8")
        print(f"{filename}: {len(rows)} lines -> {out}")


if __name__ == "__main__":
    main()
