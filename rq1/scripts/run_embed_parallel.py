"""Run chunk embedding in parallel across CPU shards and merge results."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import domain_processed_dir  # noqa: E402


def run_parallel(domain: str, shards: int = 4, threads_per_shard: int = 4, batch_size: int = 32) -> None:
    domain = domain.upper()
    p_dir = domain_processed_dir(domain)
    chunks_path = p_dir / f"chunks_{domain}.jsonl"
    out_path = p_dir / f"embeddings_{domain}.parquet"

    if not chunks_path.exists():
        raise SystemExit(f"Chunks file not found: {chunks_path}")

    print(f"=== Starting parallel embedding for {domain} ===")
    print(f"Chunks:            {chunks_path}")
    print(f"Output:            {out_path}")
    print(f"Shards:            {shards} workers")
    print(f"Threads/worker:    {threads_per_shard}")
    print(f"Batch size:        {batch_size}")

    script_path = Path(__file__).parent / "embed_chunks.py"

    procs = []
    log_files = []
    t0 = time.time()

    for s in range(shards):
        log_file = p_dir / f"embed_{domain}_shard{s}.log"
        log_files.append(log_file)
        f = open(log_file, "w", encoding="utf-8")
        cmd = [
            sys.executable,
            str(script_path),
            "--chunks",
            str(chunks_path),
            "--output",
            str(out_path),
            "--num-shards",
            str(shards),
            "--shard",
            str(s),
            "--threads",
            str(threads_per_shard),
            "--batch-size",
            str(batch_size),
        ]
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        procs.append((p, f))

    print(f"Spawned {shards} worker processes. Waiting for completion...")
    for s, (p, f) in enumerate(procs):
        p.wait()
        f.close()
        if p.returncode != 0:
            print(f"ERROR: Shard {s} failed with return code {p.returncode}. See {log_files[s]}")
            sys.exit(1)
        else:
            print(f"  Shard {s}/{shards} finished.")

    print("Merging shards...")
    merge_cmd = [
        sys.executable,
        str(script_path),
        "--chunks",
        str(chunks_path),
        "--output",
        str(out_path),
        "--num-shards",
        str(shards),
        "--merge",
    ]
    res = subprocess.run(merge_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("ERROR merging shards:", res.stderr)
        sys.exit(1)

    dt = time.time() - t0
    print(f"Parallel embedding complete in {dt:.1f}s!\n{res.stdout}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="D1", choices=["D1", "D2", "D3", "d1", "d2", "d3"])
    parser.add_argument("--shards", type=int, default=6, help="Number of parallel workers")
    parser.add_argument("--threads-per-shard", type=int, default=4, help="Torch threads per worker")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    run_parallel(args.domain, shards=args.shards, threads_per_shard=args.threads_per_shard, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
