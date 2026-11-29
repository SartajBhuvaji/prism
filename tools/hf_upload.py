"""Write a tokenizer's model card and, only when asked, upload the tokenizer to Hugging Face.

    python tools/hf_upload.py --tokenizer models/tokenizers/a23-8 \\
        --report results/tokenizer/a23-8.json --repo sartajbhuvaji/prism-ads-semantic-id-tokenizer

Without --upload this writes README.md (the model card) into the tokenizer directory and lists
what would be uploaded. With --upload it creates the repo, private unless --public is given, and
uploads the tokenizer files and the card. Uploading needs HF_TOKEN in the environment (a
fine-grained, write-scoped token) and an explicit --license, because the training data's terms
have to be decided before any release. ``--license none`` publishes without a licence, for
educational use only, and says so on the card.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prism.tokenizer.tokenizer import FILES

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "model_cards/tokenizer.md"


def _row(name: str, stats: dict[str, Any], in_training: str) -> str:
    c = stats["collisions"]
    used = " / ".join(str(level["used_codes"]) for level in stats["codebooks"])
    return (
        f"| {name} | {in_training} | {c['items']:,} | {c['collision_rate']} | "
        f"{c['largest_group']} | {used} |"
    )


VERSIONS = ROOT / "model_cards/tokenizer_versions.md"


@dataclass
class Comparison:
    """Generator results on one catalog: per-catalog IDs, this tokenizer's IDs, and optionally
    the previous version's IDs. ``files`` are the results files, shown on the card."""

    per_catalog: dict[str, Any]
    this: dict[str, Any]
    files: list[str]
    previous: dict[str, Any] | None = None


def _seen(stats: dict[str, Any]) -> bool:
    return bool(stats.get("domain_in_training", stats["in_training_data"]))


def _span(changes: list[float]) -> str:
    low, high = sorted(abs(c) for c in (min(changes), max(changes)))
    return f"{low:.0%}" if round(low, 2) == round(high, 2) else f"{low:.0%} to {high:.0%}"


def _retrieval(
    comparisons: list[Comparison],
    report: dict[str, Any] | None = None,
    overlap: dict[str, Any] | None = None,
    previous_version: str | None = None,
) -> str:
    """Retrieval table: per-catalog IDs against this tokenizer's IDs, same generator and steps."""
    if not comparisons:
        return "**Retrieval.** Not measured yet."
    with_previous = all(c.previous is not None for c in comparisons) and previous_version
    rows, changes, gains = [], [], []
    for c in comparisons:
        a, b = c.per_catalog["test_unconstrained"], c.this["test_unconstrained"]
        change = b["recall@10"] / a["recall@10"] - 1
        changes.append(change)
        row = (
            f"| {c.per_catalog['config']['dataset'].capitalize()} "
            f"| {c.per_catalog['config']['train']['max_steps'] // 1000}k "
            f"| {a['recall@10']:.4f} "
        )
        if with_previous:
            assert c.previous is not None
            p = c.previous["test_unconstrained"]
            gains.append(b["recall@10"] / p["recall@10"] - 1)
            row += f"| {p['recall@10']:.4f} "
        row += f"| {b['recall@10']:.4f} | {change:+.0%} | {a['ndcg@10']:.4f} | {b['ndcg@10']:.4f} |"
        rows.append(row)

    categories = (report or {}).get("categories", {})
    names = sorted({c.per_catalog["config"]["dataset"] for c in comparisons})
    seen = [_seen(categories[n]) for n in names if n in categories]
    if seen and all(seen):
        shares = [
            overlap["benchmarks"][n]["share"]
            for n in names
            if overlap and n in overlap.get("benchmarks", {})
        ]
        items = f", and at least {_span(shares)} of their items (matched by ASIN)" if shares else ""
        training = (
            "This tokenizer's training data includes the product categories these catalogs come "
            f"from{items}. It saw item text only, never the users' interactions."
        )
    else:
        training = "None of these catalogs is in this tokenizer's training data."

    header = "| Catalog | Training steps | Recall@10, per-catalog IDs "
    if with_previous:
        header += f"| Recall@10, v{previous_version} "
    header += "| Recall@10, this tokenizer | Change | NDCG@10, per-catalog IDs | NDCG@10, this tokenizer |"
    columns = header.count("|") - 1
    lower = "lower" if max(changes) < 0 else "different"
    summary = f"On these catalogs this tokenizer's IDs give {_span(changes)} {lower} Recall@10 than per-catalog IDs."
    if with_previous and gains:
        direction = "higher" if min(gains) > 0 else "different"
        summary += f" Against v{previous_version}, Recall@10 is {_span(gains)} {direction}."

    def still_improving(run: dict[str, Any]) -> bool:
        history = run.get("history") or []
        return bool(history) and max(history, key=lambda h: h["recall@10"]) is history[-1]

    if all(still_improving(c.this) for c in comparisons):
        summary += (
            " The generator runs with this tokenizer were still improving at their last checkpoint."
        )
    files = ", ".join(f"`{f}`" for c in comparisons for f in c.files)
    return (
        "**Retrieval.** A TIGER-style generator (about 4.9M parameters) trained on each Amazon 2014 "
        "benchmark with this tokenizer's IDs, against the same generator with IDs from a tokenizer "
        "fit on that catalog alone (3 levels plus the uniqueness code, TIGER's shape). Test set, "
        f"leave-one-out, all users, beam search with 20 beams, one seed. {training}\n\n"
        + header
        + "\n"
        + "| --- " * columns
        + "|\n"
        + "\n".join(rows)
        + f"\n\n{summary} Numbers come from {files}."
    )


def render_card(
    report: dict[str, Any],
    repo: str,
    license_id: str,
    report_path: str,
    version: str = "0",
    comparisons: list[Comparison] | None = None,
    overlap: dict[str, Any] | None = None,
    previous_version: str | None = None,
) -> str:
    config = report["config"]
    dim = config.get("projection_dim")
    explained = report.get("explained_variance_ratio")
    projection = (
        f"{dim} principal components ({explained:.1%} of the variance)"
        if dim
        else "nothing (raw embeddings)"
    )
    sources = config.get("trained_on") or []
    training = "\n".join(f"- `{s}`" for s in sources) or "- not recorded"
    if report.get("training_content"):
        training += f"\n\n{report['training_content']['items']:,} items in total."

    rows = []
    if report.get("training_content"):
        rows.append(_row("Training content", report["training_content"], "yes"))
    for name, stats in report.get("categories", {}).items():
        seen = "yes" if stats["in_training_data"] else "its category" if _seen(stats) else "no"
        rows.append(_row(f"Amazon 2014 {name}", stats, seen))

    held_out = [s for s in report.get("categories", {}).values() if not s["in_training_data"]]
    status = (
        "Version 0. The 2014 benchmark catalogs below marked as not in the training data are "
        "a held-out check."
        if held_out
        else "Version 0."
    )
    out_dim = dim or "embedding-dim"
    full = [x for x in sources if x.startswith("amazon2023-full/")]
    capped = [x for x in sources if x.startswith("amazon2023/")]
    if full and not capped:
        sampling = (
            "every item with a title in each category. Books, film, music, gift cards, magazine "
            "subscriptions and items without a category are left out"
        )
    elif capped and not full:
        sampling = "at most 250,000 items per category, sampled with a fixed seed"
    else:
        sampling = "the categories listed above"
    if license_id == "none":
        license_line = ""
        use_terms = (
            "No licence. This tokenizer is published for educational use only, because the "
            "Amazon review data it was fit on states no licence."
        )
    else:
        license_line = f"license: {license_id}\n"
        use_terms = f"Licensed under `{license_id}`. The training data's own terms are below."
    values = {
        "license_line": license_line,
        "use_terms": use_terms,
        "repo": repo,
        "status": status,
        "encoder_model": config["encoder_model"],
        "encoder_revision": config["encoder_revision"],
        "encoder_max_length": str(config["encoder_max_length"]),
        "projection": projection,
        "levels": str(config["levels"]),
        "codebook_size": str(config["codebook_size"]),
        "out_dim": str(out_dim),
        "training_data": training,
        "results": "\n".join(rows),
        "report_path": f"`{report_path}`",
        "version": version,
        "training_items": f"{report['training_content']['items']:,}"
        if report.get("training_content")
        else "an unrecorded number of",
        "retrieval": _retrieval(comparisons or [], report, overlap, previous_version),
        "sampling": sampling,
        "versions": VERSIONS.read_text().strip() if VERSIONS.exists() else f"- v{version}",
    }
    card = TEMPLATE.read_text()
    for key, value in values.items():
        card = card.replace("{{" + key + "}}", value)
    if "{{" in card:
        raise ValueError("model card template has unfilled placeholders")
    return card


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument(
        "--license", default=None, help="licence ID for the card (e.g. mit), or none"
    )
    parser.add_argument("--public", action="store_true", help="create the repo public")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--version", default="0", help="version shown on the card, e.g. 0.1")
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="PER_CATALOG.json:THIS_TOKENIZER.json[:PREVIOUS.json]",
        help="generator results to compare, repeatable; the third is the previous version's",
    )
    parser.add_argument("--previous-version", help="version of the third --compare file, e.g. 0.1")
    parser.add_argument(
        "--overlap", type=Path, help="results/data/amazon2014_in_2023.json, for the card"
    )
    parser.add_argument("--tag", help="annotated tag to create on the uploaded commit, e.g. v0.1")
    args = parser.parse_args()

    missing = [f for f in FILES if not (args.tokenizer / f).exists()]
    if missing:
        raise SystemExit(f"{args.tokenizer} is missing {missing}")
    report = json.loads(args.report.read_text())
    report_path = (
        str(args.report.resolve().relative_to(ROOT))
        if args.report.resolve().is_relative_to(ROOT)
        else args.report.name
    )

    def relative(path: Path) -> str:
        resolved = path.resolve()
        return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else path.name

    comparisons = []
    for spec in args.compare:
        paths = [Path(p) for p in spec.split(":")]
        runs = [json.loads(p.read_text()) for p in paths]
        comparisons.append(
            Comparison(
                runs[0], runs[1], [relative(p) for p in paths], runs[2] if len(runs) > 2 else None
            )
        )
    overlap = json.loads(args.overlap.read_text()) if args.overlap else None
    card = render_card(
        report,
        args.repo,
        args.license or "other",
        report_path,
        args.version,
        comparisons,
        overlap,
        args.previous_version,
    )
    (args.tokenizer / "README.md").write_text(card)
    files = [*FILES, "README.md"]
    print(f"wrote {args.tokenizer / 'README.md'}")
    print(f"files: {', '.join(files)}")

    if not args.upload:
        print(f"dry run: would upload to {args.repo} ({'public' if args.public else 'private'})")
        return 0
    if args.license is None:
        raise SystemExit("pass --license explicitly before uploading; the data terms are open")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(args.repo, private=not args.public, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo,
        folder_path=str(args.tokenizer),
        allow_patterns=files,
        commit_message=f"Upload tokenizer v{args.version}",
    )
    print(f"uploaded: {commit.commit_url}")
    if args.tag:
        existing = {t.name for t in api.list_repo_refs(args.repo).tags}
        if args.tag in existing:
            raise SystemExit(f"tag {args.tag} already exists; tags are never moved")
        api.create_tag(
            args.repo, tag=args.tag, revision=commit.oid, tag_message=f"Tokenizer {args.tag}"
        )
        print(f"tagged {args.tag} at {commit.oid[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
