"""Stage a baseline TIGER checkpoint with its model card and, only when asked, upload it.

    python tools/hf_upload_tiger.py --checkpoint models/tiger/tiger-beauty \\
        --repo sartajbhuvaji/prism-tiger-beauty --out build/hf/prism-tiger-beauty

Without --upload this writes the release into --out (the checkpoint, the catalog's semantic IDs,
the item ASINs and README.md, the card filled in from results/baselines/<name>.json and
results/bench/phase3.json) and lists the files. With --upload it creates the repo, private
unless --public is given, and uploads them. Uploading needs HF_TOKEN in the environment and an
explicit --license; ``--license none`` publishes without one, for educational use only, and the
card says so.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "model_cards/tiger.md"
BENCH = ROOT / "results/bench/phase3.json"
CHECKPOINT_FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "prism_config.yaml",
]
FILES = [*CHECKPOINT_FILES, "semantic_ids.npy", "item_asins.txt", "README.md"]

# GenRec's TIGER reproduction, "matrix recipe", 3 seeds (R@5, R@10, N@10), from its published
# results; see docs/research/docs/genrec.md.
GENREC = {
    "beauty": (0.0361, 0.0568, 0.0301),
    "sports": (0.0207, 0.0342, 0.0174),
    "toys": (0.0288, 0.0477, 0.0242),
}


def _bench_rows(name: str) -> str:
    report = json.loads(BENCH.read_text())
    results = report["models"][f"tiger/{name}"]["results"]
    rows = []
    for r in sorted(results, key=lambda r: r["beams"]):
        if r["engine"] != "hf-generate-fp16":
            continue
        q, speed = r["quality"], r["speed"]
        one = next(s for s in speed if s["batch_size"] == 1)
        best = max(speed, key=lambda s: s["requests_per_second"])
        rows.append(
            f"| {r['beams']} | {q['recall@10']:.4f} | {q['recall@all']:.4f} | "
            f"{q['validity']:.3f} | {one['p50_ms']:.1f} ms | "
            f"{best['requests_per_second']:,.0f} req/s (batch {best['batch_size']:,}) |"
        )
    return "\n".join(rows)


def _comparison(test: dict[str, float], tiger: dict[str, float], genrec: tuple[float, ...]) -> str:
    to_paper = test["recall@10"] / tiger["recall@10"] - 1
    to_genrec = test["recall@10"] / genrec[1] - 1
    return (
        f"Recall@10 is {abs(to_paper):.0%} below the TIGER paper's and "
        f"{abs(to_genrec):.0%} {'below' if to_genrec < 0 else 'above'} GenRec's reproduction."
    )


def render_card(
    name: str, repo: str, license_id: str, version: str, result: dict[str, Any], items: int
) -> str:
    cfg = result["config"]
    dataset = cfg["dataset"]
    test, tiger = result["test_unconstrained"], result["tiger_table1"]
    genrec = GENREC[dataset]
    best = max(result["history"], key=lambda h: h["recall@10"])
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
        "dataset": dataset,
        "Dataset": dataset.capitalize(),
        "parameters": f"{result['parameters']:,}",
        "vocab_size": f"{result['vocab_size']:,}",
        "items": f"{items:,}",
        "users": f"{test['users']:,}",
        "example_history": "10, 52, 7",
        "recall5": f"{test['recall@5']:.4f}",
        "recall10": f"{test['recall@10']:.4f}",
        "ndcg5": f"{test['ndcg@5']:.4f}",
        "ndcg10": f"{test['ndcg@10']:.4f}",
        "validity": f"{test['validity']:.4f}",
        "tiger_recall5": f"{tiger['recall@5']:.4f}",
        "tiger_recall10": f"{tiger['recall@10']:.4f}",
        "tiger_ndcg5": f"{tiger['ndcg@5']:.4f}",
        "tiger_ndcg10": f"{tiger['ndcg@10']:.4f}",
        "genrec_recall5": f"{genrec[0]:.4f}",
        "genrec_recall10": f"{genrec[1]:.4f}",
        "genrec_ndcg10": f"{genrec[2]:.4f}",
        "comparison": _comparison(test, tiger, genrec),
        "results_file": f"results/baselines/{name}.json",
        "bench_file": str(BENCH.relative_to(ROOT)),
        "bench_rows": _bench_rows(name),
        "train_examples": f"{result['train_examples']:,}",
        "max_steps": f"{cfg['train']['max_steps']:,}",
        "train_hours": f"{result['train_seconds'] / 3600:.1f}",
        "best_step": f"{best['step']:,}",
        "best_note": " It was the last evaluation, so longer training may still help."
        if best["step"] == result["history"][-1]["step"]
        else "",
    }
    card = TEMPLATE.read_text()
    for key, value in values.items():
        card = card.replace("{{" + key + "}}", value)
    if "{{" in card:
        raise ValueError("model card template has unfilled placeholders")
    return card


def stage(checkpoint: Path, repo: str, license_id: str, version: str, out: Path) -> list[str]:
    """Write the release into ``out`` and return its file names."""
    name = checkpoint.name
    cfg = yaml.safe_load((checkpoint / "prism_config.yaml").read_text())
    result = json.loads((ROOT / f"results/baselines/{name}.json").read_text())
    if result["name"] != cfg["name"]:
        raise SystemExit(f"{name}: results file is for {result['name']}")
    data = ROOT / "data/processed/amazon2014" / cfg["dataset"]
    sids = np.load(data / "semantic_ids" / f"{cfg['tokenizer']}.npy")
    asins = [json.loads(line)["asin"] for line in (data / "items.jsonl").open()]
    if len(asins) != len(sids):
        raise SystemExit(f"{len(asins)} ASINs for {len(sids)} semantic IDs")
    if len({tuple(r) for r in sids.tolist()}) != len(sids):
        raise SystemExit("semantic IDs are not unique")
    config = json.loads((checkpoint / "config.json").read_text())
    users = cfg["model"]["user_buckets"]
    if config["vocab_size"] != 2 + users + sids.shape[1] * 256:
        raise SystemExit(f"vocabulary {config['vocab_size']} does not fit the semantic IDs")

    out.mkdir(parents=True, exist_ok=True)
    for f in CHECKPOINT_FILES:
        shutil.copyfile(checkpoint / f, out / f)
    np.save(out / "semantic_ids.npy", sids.astype(np.int64))
    (out / "item_asins.txt").write_text("\n".join(asins) + "\n")
    (out / "README.md").write_text(render_card(name, repo, license_id, version, result, len(sids)))
    return FILES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out", type=Path, required=True, help="staging directory")
    parser.add_argument("--license", default=None, help="licence ID for the card, or none")
    parser.add_argument("--version", default="0", help="version shown on the card")
    parser.add_argument("--public", action="store_true", help="create the repo public")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--tag", help="annotated tag to create on the uploaded commit, e.g. v0")
    args = parser.parse_args()

    files = stage(args.checkpoint, args.repo, args.license or "other", args.version, args.out)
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
