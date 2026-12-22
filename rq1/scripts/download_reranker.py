"""Download BAAI/bge-reranker-v2-m3 to a local folder."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = REPO_ROOT / "models" / "bge-reranker-v2-m3"
REPO_ID = "BAAI/bge-reranker-v2-m3"

FALLBACK_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "model.safetensors",
    "pytorch_model.bin",
    "README.md",
]

REQUIRED_ANY_WEIGHT = ("model.safetensors", "pytorch_model.bin")
REQUIRED_CONFIG = "config.json"
REQUIRED_TOKENIZER_ANY = ("tokenizer.json", "sentencepiece.bpe.model")

MIRROR_API = "https://hf-mirror.com/api/models/{repo}/tree/main"
MIRROR_FILE = "https://hf-mirror.com/{repo}/resolve/main/{path}"
MODELSCOPE_FILE = (
    "https://www.modelscope.cn/models/{repo}/resolve/master/{path}"
)
HF_FILE = "https://huggingface.co/{repo}/resolve/main/{path}"

CONNECT_TIMEOUT = 20
READ_TIMEOUT = 120
CHUNK = 1024 * 1024


def log(msg: str) -> None:
    print(msg, flush=True)


def ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    return ctx


def http_get(url: str, dest: Path | None = None, resume: bool = True) -> bytes | None:
    """GET url. If dest is set, stream to dest with resume. Returns body if dest is None."""
    headers = {"User-Agent": "GeoKGraph-reranker-downloader/1.0"}
    tmp = dest.with_suffix(dest.suffix + ".part") if dest is not None else None
    existing = tmp.stat().st_size if (tmp is not None and tmp.exists()) else 0
    if dest is not None and dest.exists() and dest.stat().st_size > 0 and existing == 0:
        return None
    if resume and existing:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=CONNECT_TIMEOUT, context=ssl_context())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            log(f"    skip (404) {url}")
            return None
        if e.code == 416 and dest is not None and tmp is not None and tmp.exists():
            tmp.replace(dest)
            return None
        raise
    except Exception:
        raise

    if existing and getattr(resp, "status", 200) == 200 and "Content-Range" not in resp.headers:
        existing = 0
        if tmp is not None and tmp.exists():
            tmp.unlink()

    if dest is None:
        data = resp.read()
        resp.close()
        return data

    dest.parent.mkdir(parents=True, exist_ok=True)
    mode = "ab" if existing else "wb"
    total = resp.headers.get("Content-Length")
    try:
        total_i = int(total) + existing if total else None
    except ValueError:
        total_i = None

    started = time.time()
    written = existing
    last_log = started
    with open(tmp, mode) as fh:
        while True:
            buf = resp.read(CHUNK)
            if not buf:
                break
            fh.write(buf)
            written += len(buf)
            now = time.time()
            if now - last_log >= 5:
                mb = written / (1024 * 1024)
                extra = f" / {total_i / (1024 * 1024):.0f} MB" if total_i else ""
                rate = (written - existing) / max(now - started, 1e-6) / (1024 * 1024)
                log(f"    {dest.name}: {mb:.1f}{extra} MB  ({rate:.1f} MB/s)")
                last_log = now
    resp.close()
    tmp.replace(dest)
    mb = dest.stat().st_size / (1024 * 1024)
    log(f"    wrote {dest.name} ({mb:.1f} MB)")
    return None


def list_mirror_files(repo: str) -> list[str]:
    url = MIRROR_API.format(repo=repo)
    log(f"[list] {url}")
    raw = http_get(url)
    if not raw:
        raise RuntimeError("empty tree listing")
    items = json.loads(raw.decode("utf-8"))
    paths = []
    for it in items:
        if it.get("type") == "file" and it.get("path"):
            paths.append(it["path"])
        elif it.get("type") == "directory":
            continue
    if not paths:
        raise RuntimeError(f"no files in listing: {items[:3]!r}")
    return paths


def is_complete(dest: Path) -> bool:
    if not (dest / REQUIRED_CONFIG).is_file():
        return False
    if not any((dest / n).is_file() and (dest / n).stat().st_size > 10_000_000 for n in REQUIRED_ANY_WEIGHT):
        return False
    if not any((dest / n).is_file() for n in REQUIRED_TOKENIZER_ANY):
        return False
    return True


def verify(dest: Path) -> None:
    ok = is_complete(dest)
    log(f"[verify] {dest}")
    for name in (REQUIRED_CONFIG, *REQUIRED_TOKENIZER_ANY, *REQUIRED_ANY_WEIGHT):
        p = dest / name
        if p.is_file():
            log(f"    OK  {name:28s} {p.stat().st_size:>12d} bytes")
        else:
            log(f"    --  {name}")
    if not ok:
        raise SystemExit(f"INCOMPLETE: {dest} is missing config, tokenizer, or weights")
    log("[verify] complete")


def download_file_list(dest: Path, files: list[str], url_tmpl: str, repo: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for rel in files:
        # skip LFS pointer-only / git internals
        if rel.startswith(".") and rel not in (".gitattributes",):
            continue
        if rel.endswith(".md") and rel != "README.md":
            continue
        out = dest / rel
        if out.exists() and out.stat().st_size > 0:
            head = out.read_bytes()[:80]
            is_lfs_pointer = head.startswith(b"version https://git-lfs.github.com")
            too_small_weight = rel.endswith((".safetensors", ".bin")) and out.stat().st_size < 10_000_000
            if is_lfs_pointer or too_small_weight:
                log(f"  replacing incomplete/LFS pointer {rel} ({out.stat().st_size} bytes)")
                out.unlink()
            else:
                log(f"  skip existing {rel}")
                continue
        url = url_tmpl.format(repo=repo, path=rel)
        log(f"  GET {url}")
        try:
            http_get(url, dest=out, resume=True)
        except urllib.error.HTTPError as e:
            log(f"    HTTP {e.code} for {rel}")
            if e.code == 404:
                continue
            raise
        except Exception as e:
            log(f"    FAIL {rel}: {type(e).__name__}: {e}")
            raise


def try_huggingface_hub(dest: Path, endpoint: str) -> None:
    os.environ["HF_ENDPOINT"] = endpoint
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    from huggingface_hub import snapshot_download

    log(f"[huggingface_hub] endpoint={endpoint} dest={dest}")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(dest),
        resume_download=True,
        max_workers=2,
    )


def try_modelscope_sdk(dest: Path) -> None:
    from modelscope.hub.snapshot_download import snapshot_download as ms_download

    log(f"[modelscope SDK] dest={dest}")
    ms_download(REPO_ID, local_dir=str(dest))


def run(source: str, dest: Path) -> None:
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {REPO_ID}")
    log(f"Destination: {dest}")
    log(f"Source:      {source}")

    if source == "auto":
        order = ["mirror", "modelscope", "hf"]
    else:
        order = [source]

    errors: list[str] = []
    for src in order:
        if is_complete(dest):
            log("Already complete — skipping download.")
            break
        log(f"\n=== trying {src} ===")
        try:
            if src == "mirror":
                try:
                    files = list_mirror_files(REPO_ID)
                    log(f"  {len(files)} files from mirror API")
                except Exception as e:
                    log(f"  tree API failed ({e}); using hardcoded file list")
                    files = list(FALLBACK_FILES)
                download_file_list(dest, files, MIRROR_FILE, REPO_ID)
            elif src == "modelscope":
                try:
                    try_modelscope_sdk(dest)
                except ImportError:
                    log("  modelscope not installed; HTTP fallback")
                    log("  (pip install modelscope  if you want the SDK path)")
                    download_file_list(dest, FALLBACK_FILES, MODELSCOPE_FILE, REPO_ID)
            elif src == "hf":
                log("  WARNING: huggingface.co is usually unreachable on this host.")
                try:
                    try_huggingface_hub(dest, "https://huggingface.co")
                except ImportError:
                    download_file_list(dest, FALLBACK_FILES, HF_FILE, REPO_ID)
            elif src == "hf-hub-mirror":
                try_huggingface_hub(dest, "https://hf-mirror.com")
            else:
                raise SystemExit(f"unknown source {src}")
        except Exception as e:
            msg = f"{src}: {type(e).__name__}: {e}"
            errors.append(msg)
            log(f"  {msg}")
            continue
        if is_complete(dest):
            break

    verify(dest)
    pointer = dest / "LOCAL_PATH.txt"
    pointer.write_text(str(dest) + "\n", encoding="utf-8")
    log(f"\nDone. Load with:")
    log(f"  FlagReranker({str(dest)!r}, use_fp16=True)")
    log("HybridRerank / GeoKGraph will pick this path up automatically.")
    if errors:
        log("Earlier attempts that failed:")
        for e in errors:
            log(f"  - {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="auto",
        choices=["auto", "mirror", "modelscope", "hf", "hf-hub-mirror"],
        help="Download backend. auto = mirror then modelscope then hf.",
    )
    parser.add_argument(
        "--dest",
        default=str(DEFAULT_DEST),
        help="Local directory for the checkpoint.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check dest and exit (no download).",
    )
    parser.add_argument(
        "--clean-partial",
        action="store_true",
        help="Delete *.part resume files under dest before downloading.",
    )
    args = parser.parse_args()
    dest = Path(args.dest)
    if args.clean_partial and dest.exists():
        for p in dest.rglob("*.part"):
            log(f"removing {p}")
            p.unlink()
    if args.verify_only:
        verify(dest)
        return
    run(args.source, dest)


if __name__ == "__main__":
    main()
