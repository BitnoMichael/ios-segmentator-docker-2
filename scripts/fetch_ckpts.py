#!/usr/bin/env python3
"""Download the public ToothGroupNetwork checkpoints from Google Drive.

The upstream README points at a shared Drive folder that contains
``ckpts(challenge).zip`` (the checkpoints submitted to the 3DTeethSeg'22
challenge). The archive unpacks into a ``ckpts/`` directory with ``.h5`` files
(torch ``state_dict`` pickles despite the extension).

Usage: python fetch_ckpts.py --dest /app/tgn/ckpts
"""
from __future__ import annotations  # py3.8: keep PEP 585 annotations unevaluated

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

DEFAULT_FILE_ID = "1R2sMFYbb5IvOJL-1x38mJMs0EGFzdQyJ"
DEFAULT_URL = f"https://drive.google.com/uc?id={DEFAULT_FILE_ID}"
MIN_BYTES = 100 * 1024 * 1024  # the archive is ~577 MB; anything smaller is an error page


def download(url: str, dest: Path) -> None:
    import gdown

    dest.parent.mkdir(parents=True, exist_ok=True)
    result = gdown.download(url=url, output=str(dest), quiet=False, fuzzy=True)
    if result is None or not dest.is_file():
        raise RuntimeError("gdown did not produce a file")
    size = dest.stat().st_size
    if size < MIN_BYTES:
        raise RuntimeError(f"downloaded file is only {size} bytes, expected > {MIN_BYTES}")
    with dest.open("rb") as fh:
        if fh.read(2) != b"PK":
            raise RuntimeError("downloaded file is not a zip archive")


def unpack(archive: Path, dest: Path) -> list[Path]:
    tmp = dest.parent / (dest.name + "__unpacked")
    if tmp.exists():
        shutil.rmtree(tmp)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(tmp)

    dest.mkdir(parents=True, exist_ok=True)
    found: list[Path] = []
    for path in tmp.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".h5", ".pth", ".pt", ".ckpt"}:
            target = dest / path.name
            shutil.move(str(path), target)
            found.append(target)
    shutil.rmtree(tmp)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", required=True, help="directory to put the *.h5 checkpoints in")
    parser.add_argument("--file-id", default=DEFAULT_FILE_ID)
    parser.add_argument("--url", default=None)
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    dest = Path(args.dest)
    tmp_dir = Path(os.environ.get("TMPDIR", "/tmp"))
    archive = tmp_dir / "tgn_ckpts.zip"

    url = args.url or f"https://drive.google.com/uc?id={args.file_id}"
    print(f"[fetch_ckpts] downloading {url} -> {archive}", flush=True)
    download(url, archive)
    files = unpack(archive, dest)
    if not args.keep_archive:
        archive.unlink(missing_ok=True)
    if not files:
        print("[fetch_ckpts] ERROR: archive contained no checkpoints", file=sys.stderr)
        return 1
    for path in sorted(files):
        print(f"[fetch_ckpts] {path.name}  {path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
