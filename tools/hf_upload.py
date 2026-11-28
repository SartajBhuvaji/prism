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


def _retrieval(pairs: list[tuple[dict[str, Any], dict[str, Any], str, str]]) -> str:
    """Retrieval table: per-catalog IDs against this tokenizer's IDs, same generator and steps."""
    if not pairs:
        return "**Retrieval.** Not measured yet."
    rows, changes = [], []
    for per_catalog, this, _, _ in pairs:
        a, b = per_catalog["test_unconstrained"], this["test_unconstrained"]
        change = b["recall@10"] / a["recall@10"] - 1
        changes.append(change)
        rows.append(
            f"| {per_catalog['config']['dataset'].capitalize()} "
            f"| {per_catalog['config']['train']['max_steps'] // 1000}k "
            f"| {a['recall@10']:.4f} | {b['recall@10']:.4f} | {change:+.0%} "
            f"| {a['ndcg@10']:.4f} | {b['ndcg@10']:.4f} |"
        )
    files = ", ".join(f"`{p}`" for pair in pairs for p in pair[2:])
    return (
        "**Retrieval.** A TIGER-style generator (about 4.9M parameters) trained on each Amazon 2014 "
        "benchmark with this tokenizer's IDs, against the same generator with IDs from a tokenizer "
        "fit on that catalog alone (3 levels plus the uniqueness code, TIGER's shape). Test set, "
        "leave-one-out, all users, beam search with 20 beams. None of these catalogs is in this "
        "tokenizer's training data.\n\n"
        "| Catalog | Training steps | Recall@10, per-catalog IDs | Recall@10, this tokenizer "
        "| Change | NDCG@10, per-catalog IDs | NDCG@10, this tokenizer |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        + "\n".join(rows)
        + f"\n\nOn these catalogs this tokenizer's IDs give {abs(max(changes)):.0%} to "
        f"{abs(min(changes)):.0%} lower Recall@10 than per-catalog IDs, even though its collision "
        "rates below are lower. The generator runs with this tokenizer were still improving at their "
        f"last checkpoint. Numbers come from {files}."
    )


def render_card(
    report: dict[str, Any],
    repo: str,
    license_id: str,
    report_path: str,
    version: str = "0",
    pairs: list[tuple[dict[str, Any], dict[str, Any], str, str]] | None = None,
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
        rows.append(
            _row(f"Amazon 2014 {name}", stats, "yes" if stats["in_training_data"] else "no")
        )

    held_out = [s for s in report.get("categories", {}).values() if not s["in_training_data"]]
    status = (
        "Version 0. The 2014 benchmark catalogs below marked as not in the training data are "
        "a held-out check."
        if held_out
        else "Version 0."
    )
    out_dim = dim or "embedding-dim"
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
        "retrieval": _retrieval(pairs or []),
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
        metavar="PER_CATALOG.json:THIS_TOKENIZER.json",
        help="generator results to compare, repeatable",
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

    pairs = []
    for spec in args.compare:
        a, b = (Path(p) for p in spec.split(":"))
        pairs.append(
            (json.loads(a.read_text()), json.loads(b.read_text()), relative(a), relative(b))
        )
    card = render_card(report, args.repo, args.license or "other", report_path, args.version, pairs)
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
