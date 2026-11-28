"""Print BibTeX entries for arXiv IDs, using the public arXiv API.

    python tools/arxiv_bib.py 2506.16655 2406.18665 >> docs/latex/references.bib

The citation key is <first author surname><year><first title word>, lowercased,
for example tran2025arch. Check the output before committing it: arXiv titles
and author lists are what the authors submitted, not the published version.
"""

from __future__ import annotations

import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query?id_list={ids}&max_results=100"
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _key(surname: str, year: str, title: str) -> str:
    word = re.sub(r"[^a-z0-9]", "", title.split(":")[0].split()[0].lower())
    return f"{re.sub(r'[^a-z]', '', surname.lower())}{year}{word}"


def fetch(ids: list[str]) -> list[str]:
    with urllib.request.urlopen(API.format(ids=",".join(ids)), timeout=30) as resp:
        root = ET.fromstring(resp.read())

    entries = []
    for entry in root.findall("a:entry", NS):
        title = _clean(entry.findtext("a:title", "", NS))
        if title == "Error":
            raise SystemExit(f"arXiv error: {_clean(entry.findtext('a:summary', '', NS))}")
        arxiv_id = entry.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1]
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
        year = entry.findtext("a:published", "", NS)[:4]
        names = [_clean(a.findtext("a:name", "", NS)) for a in entry.findall("a:author", NS)]
        surnames = [n.split()[-1] for n in names]
        category = entry.find("x:primary_category", NS)
        archive = category.get("term") if category is not None else "cs.LG"

        entries.append(
            "\n".join(
                [
                    f"@misc{{{_key(surnames[0], year, title)},",
                    f"  title = {{{title}}},",
                    f"  author = {{{' and '.join(names)}}},",
                    f"  year = {{{year}}},",
                    f"  eprint = {{{arxiv_id}}},",
                    "  archivePrefix = {arXiv},",
                    f"  note = {{arXiv:{arxiv_id}}},",
                    f"  primaryClass = {{{archive}}},",
                    "}",
                ]
            )
        )
    return entries


def main() -> int:
    ids = sys.argv[1:]
    if not ids:
        print(__doc__)
        return 1
    print("\n\n".join(fetch(ids)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
