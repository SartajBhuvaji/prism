"""Stage the pretrained generator with its model card and, only when asked, upload it.

    python tools/hf_upload_generator.py --checkpoint models/pretrain/decoder-100m-release \\
        --data data/processed/amazon2023-5core/release \\
        --repo sartajbhuvaji/prism-ads-semantic-id-generative-retrieval-100m \\
        --out build/hf/prism-ads-semantic-id-generative-retrieval-100m

Without --upload this writes the release into --out (the checkpoint, the catalog's semantic IDs,
item ASINs and categories, and README.md, the card filled in from results/pretrain/<name>.json
and results/finetune/recipe.json) and lists the files. With --upload it creates the repo, private
unless --public is given, and uploads them. Uploading needs HF_TOKEN in the environment and an
explicit --license; ``--license none`` publishes without one, for educational use only, and the
card says so.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from hf_upload_tiger import GENREC

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "model_cards/generator.md"
RECIPE = ROOT / "results/finetune/recipe.json"
# The sibling pretrained without the benchmarks' categories: its zero-shot test is the one the
# card quotes, since the released model has seen those categories.
HELD_OUT = ROOT / "results/pretrain/decoder-100m.json"
CHECKPOINT_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "prism_config.yaml",
]
FILES = [
    *CHECKPOINT_FILES,
    "semantic_ids.npy",
    "item_asins.txt.gz",
    "item_categories.npy",
    "categories.txt",
    "README.md",
]
# Three Video Games items whose IDs share their first two codes, for the card's example.
EXAMPLE_HISTORY = ("B001G60JHQ", "B07CBNNSQ4", "B0BYPDQN2W")
BENCHMARKS = {"beauty": "Beauty", "sports": "Sports", "toys": "Toys"}


def _category_rows(result: dict[str, Any]) -> str:
    model, popular = result["in_domain_test"], result["in_domain_most_popular"]
    return "\n".join(
        f"| {c.replace('_', ' ')} | {model[c]['recall@10']:.4f} | {model[c]['ndcg@10']:.4f} | "
        f"{popular[c]['recall@10']:.4f} |"
        for c in model
    )


def _finetune_rows(recipe: dict[str, Any]) -> str:
    rows = []
    for key, name in BENCHMARKS.items():
        test = recipe["test"][key]
        pre, scratch = test["pretrained"], test["scratch"]
        run = json.loads((ROOT / "results/finetune" / f"{pre['runs'][0]}.json").read_text())
        rows.append(
            f"| {name} | {pre['mean']:.4f} ± {pre['sd']:.4f} | "
            f"{scratch['mean']:.4f} ± {scratch['sd']:.4f} | +{test['gain']:.0%} | "
            f"{run['tiger_table1']['recall@10']:.4f} | {GENREC[key][1]:.4f} |"
        )
    return "\n".join(rows)


def render_card(repo: str, license_id: str, version: str, result: dict[str, Any]) -> str:
    data, cfg = result["data"], result["config"]
    model, popular = result["in_domain_test"], result["in_domain_most_popular"]
    mean, popular_mean = result["in_domain_test_mean"], result["in_domain_most_popular_mean"]
    wins = sum(model[c]["recall@10"] > popular[c]["recall@10"] for c in model)
    held_out = json.loads(HELD_OUT.read_text())["zero_shot_test"]
    zs = [v["constrained"]["recall@10"] / v["most_popular"]["recall@10"] for v in held_out.values()]
    best = max(result["history"], key=lambda h: h["recall@10"])
    beauty = "All_Beauty"
    if license_id == "none":
        license_line = ""
        use_terms = (
            "No licence. This model is published for educational use only, because the Amazon "
            "review data it was trained on states no licence."
        )
    else:
        license_line = f"license: {license_id}\n"
        use_terms = f"Licensed under `{license_id}`. The training data's own terms are below."
    values = {
        "license_line": license_line,
        "use_terms": use_terms,
        "repo": repo,
        "repo_name": repo.split("/")[-1],
        "version": version,
        "parameters": f"{result['parameters']:,}",
        "vocab_size": f"{result['vocab_size']:,}",
        "categories": str(len(data["categories"])),
        "category_list": ", ".join(c.replace("_", " ") for c in data["categories"]),
        "ratings": f"{data['ratings'] / 1e6:.0f}",
        "items": f"{data['items'] / 1e6:.1f}",
        "items_exact": f"{data['items']:,}",
        "sequences": f"{data['sequences'] / 1e6:.1f}",
        "examples": f"{data['training_examples'] / 1e6:.1f}",
        "collision": f"{data['collision_rate'] * 100:.0f}",
        "largest_group": str(data["largest_collision_group"]),
        "largest_group_minus_one": str(data["largest_collision_group"] - 1),
        "example_history": ", ".join(f'"{a}"' for a in EXAMPLE_HISTORY),
        "validity_pct": f"{mean['validity'] * 100:.3f}",
        "users_per_category": f"{cfg['eval']['users_per_category']:,}",
        "all_beauty_users": str(model[beauty]["users"]),
        "all_beauty_pop_hits": f"{popular[beauty]['recall@10'] * model[beauty]['users']:.0f}",
        "results_file": f"results/pretrain/{result['name']}.json",
        "recipe_file": str(RECIPE.relative_to(ROOT)),
        "category_rows": _category_rows(result),
        "finetune_rows": _finetune_rows(json.loads(RECIPE.read_text())),
        "mean_recall10": f"{mean['recall@10']:.4f}",
        "mean_ndcg10": f"{mean['ndcg@10']:.4f}",
        "popular_recall10": f"{popular_mean['recall@10']:.4f}",
        "wins": str(wins),
        "ratio": f"{mean['recall@10'] / popular_mean['recall@10']:.1f}",
        "zs_min": f"{min(zs) * 100:.0f}",
        "zs_max": f"{max(zs) * 100:.0f}",
        "steps": f"{result['history'][-1]['step']:,}",
        "budget": f"{cfg['train']['max_steps']:,}",
        "epochs": f"{result['epochs_seen']:.2f}",
        "hours": f"{result['train_seconds'] / 3600:.1f}",
        "best_step": f"{best['step']:,}",
    }
    card = TEMPLATE.read_text()
    for key, value in values.items():
        card = card.replace("{{" + key + "}}", value)
    if "{{" in card:
        raise ValueError("model card template has unfilled placeholders")
    return card


def stage(
    checkpoint: Path, data: Path, repo: str, license_id: str, version: str, out: Path
) -> list[str]:
    """Write the release into ``out`` and return its file names."""
    cfg = yaml.safe_load((checkpoint / "prism_config.yaml").read_text())
    result = json.loads((ROOT / f"results/pretrain/{cfg['name']}.json").read_text())
    stats = json.loads((data / "stats.json").read_text())
    sids = np.load(checkpoint / "semantic_ids.npy")
    with gzip.open(data / "catalog_asins.txt.gz", "rt") as f:
        asins = f.read().split()
    category = np.load(data / "catalog_category.npy")
    if not len(asins) == len(sids) == len(category) == stats["items"] == result["data"]["items"]:
        raise SystemExit(
            f"{len(asins)} ASINs, {len(sids)} semantic IDs, {len(category)} categories"
        )
    if stats["categories"] != result["data"]["categories"]:
        raise SystemExit("the data's categories differ from the results file's")
    if len(np.unique(sids, axis=0)) != len(sids):
        raise SystemExit("semantic IDs are not unique")
    config = json.loads((checkpoint / "config.json").read_text())
    levels, codebook = stats["levels"], stats["codebook_size"]
    if config["vocab_size"] != 2 + stats["user_buckets"] + levels * codebook:
        raise SystemExit(f"vocabulary {config['vocab_size']} does not fit the semantic IDs")
    if sids.shape[1] != levels or int(sids.max()) >= codebook:
        raise SystemExit("semantic IDs do not fit the vocabulary's levels and codebook")

    out.mkdir(parents=True, exist_ok=True)
    for name in CHECKPOINT_FILES:
        shutil.copyfile(checkpoint / name, out / name)
    np.save(out / "semantic_ids.npy", sids)
    shutil.copyfile(data / "catalog_asins.txt.gz", out / "item_asins.txt.gz")
    np.save(out / "item_categories.npy", category)
    (out / "categories.txt").write_text("\n".join(stats["categories"]) + "\n")
    (out / "README.md").write_text(render_card(repo, license_id, version, result))
    return FILES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="the pretraining data folder")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", type=Path, required=True, help="staging directory")
    parser.add_argument("--license", default=None, help="licence ID for the card, or none")
    parser.add_argument("--version", default="0", help="version shown on the card")
    parser.add_argument("--public", action="store_true", help="create the repo public")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--tag", help="annotated tag to create on the uploaded commit, e.g. v0")
    args = parser.parse_args()

    files = stage(
        args.checkpoint, args.data, args.repo, args.license or "other", args.version, args.out
    )
    print(f"staged {args.out}: {', '.join(files)}")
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
        folder_path=str(args.out),
        allow_patterns=files,
        commit_message=f"Upload {args.checkpoint.name} v{args.version}",
    )
    print(f"uploaded: {commit.commit_url}")
    if args.tag:
        existing = {t.name for t in api.list_repo_refs(args.repo).tags}
        if args.tag in existing:
            raise SystemExit(f"tag {args.tag} already exists; tags are never moved")
        api.create_tag(
            args.repo,
            tag=args.tag,
            revision=commit.oid,
            tag_message=f"{args.checkpoint.name} {args.tag}",
        )
        print(f"tagged {args.tag} at {commit.oid[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
