"""Stage the generator's Space demo and, only when asked, upload it.

    python tools/hf_upload_space.py --titles build/titles \\
        --space sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-demo --out build/hf/space

Without --upload this copies spaces/generator_demo (app, logic, requirements, card) and the title
files from tools/build_item_titles.py into --out, checks that the titles fit the model's catalog,
and lists the files. With --upload it creates the Gradio Space, private unless --public is given,
and uploads them. Uploading needs HF_TOKEN in the environment.
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "spaces/generator_demo"
APP_FILES = ["README.md", "app.py", "recommender.py", "requirements.txt"]
TITLE_FILES = ["item_titles.txt.gz", "item_ratings.npy"]


def check_titles(titles: Path, items: int) -> int:
    """Check the title files cover ``items`` items; return how many have a title."""
    with gzip.open(titles / "item_titles.txt.gz", "rt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    ratings = np.load(titles / "item_ratings.npy")
    if not len(lines) == len(ratings) == items:
        raise SystemExit(f"{len(lines)} titles and {len(ratings)} ratings for {items} items")
    return sum(bool(t) for t in lines)


def stage(titles: Path, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    for name in APP_FILES:
        shutil.copyfile(APP / name, out / name)
    for name in TITLE_FILES:
        shutil.copyfile(titles / name, out / name)
    return APP_FILES + TITLE_FILES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--titles", type=Path, required=True, help="build_item_titles.py's --out")
    parser.add_argument("--space", required=True)
    parser.add_argument("--out", type=Path, required=True, help="staging directory")
    parser.add_argument("--items", type=int, default=3_888_823, help="items in the model's catalog")
    parser.add_argument("--public", action="store_true", help="create the Space public")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    with_title = check_titles(args.titles, args.items)
    print(f"{with_title:,} of {args.items:,} items have a title")
    files = stage(args.titles, args.out)
    print(f"staged {args.out}: {', '.join(files)}")
    if not args.upload:
        print(f"dry run: would upload to {args.space} ({'public' if args.public else 'private'})")
        return 0
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(
        args.space, repo_type="space", space_sdk="gradio", private=not args.public, exist_ok=True
    )
    commit = api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=str(args.out),
        allow_patterns=files,
        commit_message="Upload the demo",
    )
    print(f"uploaded: {commit.commit_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
