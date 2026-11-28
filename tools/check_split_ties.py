"""How same-day reviews decide the leave-one-out targets on the Amazon 2014 benchmarks.

    python tools/check_split_ties.py

Review times are whole days, and the 5-core review files are sorted by product ID (ASIN). The
loader keeps file order for reviews on the same day, so when a user's last two reviews share a
date, the product with the larger ASIN becomes the test target. This script measures how often
that happens and how it shifts the targets, using a most-popular baseline (no model) so the
effect is a property of the split, not of any method. Writes results/data/amazon2014_ties.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from prism.bench.metrics import recall_at_k
from prism.data import amazon

ROOT = Path(__file__).resolve().parent.parent


def check(category: str) -> dict[str, Any]:
    data = ROOT / "data/processed/amazon2014" / category
    sequences = amazon.load_sequences(data)
    asin_of = {item["index"]: item["asin"] for item in amazon.load_items(data)}
    index_of = {asin: index for index, asin in asin_of.items()}

    times: dict[str, dict[int, int]] = {}
    previous, rows, sorted_pairs = "", 0, 0
    for review in amazon.iter_reviews(
        ROOT / "data/raw/amazon2014" / amazon.reviews_filename(category)
    ):
        times.setdefault(review.user, {})[index_of[review.item]] = review.time
        sorted_pairs += review.item >= previous
        previous, rows = review.item, rows + 1

    popularity = Counter(i for s in sequences.values() for i in s[:-2])
    top10 = [i for i, _ in popularity.most_common(10)]

    def most_popular(users: list[str]) -> dict[str, float]:
        valid = recall_at_k([top10] * len(users), [sequences[u][-2] for u in users], 10)
        test = recall_at_k([top10] * len(users), [sequences[u][-1] for u in users], 10)
        return {
            "users": len(users),
            "valid_recall@10": round(valid, 4),
            "test_recall@10": round(test, 4),
        }

    same_day = [u for u, s in sequences.items() if times[u][s[-1]] == times[u][s[-2]]]
    same = set(same_day)
    different_day = [u for u in sequences if u not in same]
    larger_asin_last = sum(
        1 for u in same_day if asin_of[sequences[u][-1]] > asin_of[sequences[u][-2]]
    )

    def mean_popularity(position: int) -> float:
        return round(sum(popularity[s[position]] for s in sequences.values()) / len(sequences), 2)

    return {
        "review_rows": rows,
        "share_of_rows_in_asin_order": round(sorted_pairs / rows, 4),
        "users": len(sequences),
        "share_last_two_same_day": round(len(same_day) / len(sequences), 4),
        "share_same_day_with_larger_asin_as_test": round(larger_asin_last / len(same_day), 4),
        "mean_training_popularity_of_target": {
            "valid": mean_popularity(-2),
            "test": mean_popularity(-1),
        },
        "most_popular_baseline": {
            "all_users": most_popular(list(sequences)),
            "same_day_users": most_popular(same_day),
            "different_day_users": most_popular(different_day),
        },
    }


def main() -> int:
    results = {category: check(category) for category in amazon.CATEGORIES}
    for category, r in results.items():
        mp = r["most_popular_baseline"]
        print(
            f"{category}: last two on the same day for {r['share_last_two_same_day']:.1%} of users; "
            f"MostPop R@10 valid/test {mp['all_users']['valid_recall@10']}/{mp['all_users']['test_recall@10']} "
            f"(same-day {mp['same_day_users']['valid_recall@10']}/{mp['same_day_users']['test_recall@10']}, "
            f"different-day {mp['different_day_users']['valid_recall@10']}/{mp['different_day_users']['test_recall@10']})"
        )
    path = ROOT / "results/data/amazon2014_ties.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
