#!/usr/bin/env python3
"""Upload the produced segmentation mask to a Hugging Face dataset repo.

Used by the image entrypoint when both ``HF_UPLOAD_REPO`` and ``HF_TOKEN`` are set.

    python upload_result.py --file /data/mask.ply --repo_id user/dataset \
        --path_in_repo scans/mask.ply
"""
import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="local file to upload")
    parser.add_argument("--repo_id", required=True, help="target repo, e.g. user/dataset")
    parser.add_argument("--path_in_repo", default=None, help="destination path inside the repo")
    parser.add_argument("--repo_type", default="dataset", choices=["dataset", "model"])
    args = parser.parse_args()

    if not os.path.isfile(args.file):
        print(f"[upload] file not found: {args.file}", file=sys.stderr)
        return 1
    if not os.environ.get("HF_TOKEN"):
        print("[upload] HF_TOKEN is not set", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    path_in_repo = args.path_in_repo or os.path.basename(args.file)
    api.upload_file(
        path_or_fileobj=args.file,
        path_in_repo=path_in_repo,
        repo_id=args.repo_id,
        repo_type=args.repo_type,
    )
    print(f"[upload] {args.file} -> {args.repo_id}/{path_in_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
