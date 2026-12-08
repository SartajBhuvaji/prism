"""Look up each catalog item's title and rating count in the Amazon Reviews 2023 metadata.

    python tools/build_item_titles.py --release build/hf/prism-ads-semantic-id-generative-retrieval-100m \\
        --out build/titles

--release is a staged release (``item_asins.txt.gz``, ``item_categories.npy``, ``categories.txt``,
as written by tools/hf_upload_generator.py). Each category's metadata file is streamed from the
Hub and only the titles of that category's catalog items are kept, so nothing large is stored and
memory stays small. A finished category is written to ``<out>/<category>.tsv`` and skipped on a
rerun; a dropped connection resumes from the last byte read. The results are in the catalog's
order: ``item_titles.txt.gz`` has one title per line, empty where the metadata has none, and
``item_ratings.npy`` the number of ratings each item has on Amazon (``rating_number``, 0 if
missing), a popularity measure for ranking search results.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
    "raw/meta_categories/meta_{category}.jsonl"
)
SPACE = re.compile(r"\s+")


def clean(title: str | None) -> str:
    """One line, single spaces: titles go in a line-per-item file."""
    return SPACE.sub(" ", title or "").strip()


def read_catalog(release: Path) -> tuple[list[str], np.ndarray, list[str]]:
    with gzip.open(release / "item_asins.txt.gz", "rt") as f:
        asins = f.read().split()
    category = np.load(release / "item_categories.npy")
    names = (release / "categories.txt").read_text().split()
    if len(asins) != len(category):
        raise SystemExit(f"{len(asins)} ASINs but {len(category)} categories")
    return asins, category, names


def titles_from_lines(lines: Iterable[bytes | str], wanted: set[str]) -> dict[str, tuple[int, str]]:
    """(rating count, title) of the wanted ASINs among JSON lines of metadata."""
    found = {}
    for line in lines:
        if not line.strip():
            continue
        record = json.loads(line)
        asin = record.get("parent_asin")
        if asin in wanted:
            found[asin] = (int(record.get("rating_number") or 0), clean(record.get("title")))
    return found


def _stream_lines(url: str, retries: int = 20) -> Iterator[bytes]:
    """Yield the lines of a remote file, resuming with a Range request after a dropped connection."""
    import requests  # type: ignore[import-untyped,unused-ignore]

    offset, partial, failures = 0, b"", 0
    while True:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as response:
                response.raise_for_status()
                if offset and response.status_code != 206:
                    raise RuntimeError("the server ignored the Range request")
                for chunk in response.iter_content(chunk_size=1 << 20):
                    offset += len(chunk)
                    partial += chunk
                    *complete, partial = partial.split(b"\n")
                    yield from complete
            if partial:
                yield partial
            return
        except (requests.RequestException, RuntimeError) as error:
            failures += 1
            if failures > retries:
                raise
            print(f"{url.rsplit('/', 1)[-1]}: {error}; resuming at byte {offset}", flush=True)
            time.sleep(min(60, 5 * failures))


def fetch_category(category: str, wanted: list[str], out: Path) -> tuple[str, int, int]:
    """Write ``<out>/<category>.tsv`` (ASIN, ratings, title) for the wanted ASINs; return counts."""
    done = out / f"{category}.tsv"
    if done.exists():
        return category, done.read_text(encoding="utf-8").count("\n"), len(wanted)
    found = titles_from_lines(_stream_lines(URL.format(category=category)), set(wanted))
    out.mkdir(parents=True, exist_ok=True)
    tmp = done.with_suffix(".part")
    rows = "".join(f"{asin}\t{n}\t{title}\n" for asin, (n, title) in found.items())
    tmp.write_text(rows, encoding="utf-8")
    tmp.rename(done)
    return category, len(found), len(wanted)


def assemble(asins: list[str], out: Path, names: list[str]) -> tuple[int, int]:
    """Write the titles and rating counts in catalog order; return (with a title, items)."""
    title, ratings = {}, {}
    for name in names:
        for row in (out / f"{name}.tsv").read_text(encoding="utf-8").splitlines():
            asin, n, text = row.split("\t", 2)
            title[asin], ratings[asin] = text, int(n)
    lines = [title.get(asin, "") for asin in asins]
    np.save(out / "item_ratings.npy", np.array([ratings.get(a, 0) for a in asins], dtype=np.int32))
    with gzip.open(out / "item_titles.txt.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        f.write("\n".join(lines) + "\n")
    return sum(bool(t) for t in lines), len(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, help="categories streamed at once")
    args = parser.parse_args()

    asins, category, names = read_catalog(args.release)
    args.out.mkdir(parents=True, exist_ok=True)
    by_category = {
        n: [asins[i] for i in np.flatnonzero(category == k)] for k, n in enumerate(names)
    }
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(fetch_category, n, by_category[n], args.out)
            for n in sorted(names, key=lambda n: -len(by_category[n]))
        ]
        for job in as_completed(jobs):
            name, found, wanted = job.result()
            print(f"{name}: {found:,} of {wanted:,} titles", flush=True)
    with_title, total = assemble(asins, args.out, names)
    print(
        f"wrote {args.out / 'item_titles.txt.gz'}: {with_title:,} of {total:,} items have a title"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
