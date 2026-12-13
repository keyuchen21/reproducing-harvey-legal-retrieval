"""Recompute the pre-recorded paired percentile intervals with NumPy."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from replay import evaluate, read_trace


def main():
    scores = evaluate(read_trace())
    ref = json.loads((ROOT / "results/summary.json").read_text())["contrasts"]
    draws = np.random.default_rng(42).integers(99, size=(20000, 99))
    print("| Comparison | Metric | Difference | Paired 95% interval |")
    print("|---|---|---:|---:|")
    for name, expected in ref.items():
        after, before = name.split(" vs ")
        diff = np.array(scores[after]) - np.array(scores[before])
        interval = np.quantile(diff[draws].mean(axis=1), [.025, .975], axis=0)
        for actual, key in [(diff.mean(0), "delta"), ((diff > 0).sum(0), "wins"),
                            ((diff < 0).sum(0), "losses"), (interval, "ci95")]:
            np.testing.assert_allclose(actual, expected[key], atol=1e-12, rtol=0)
        for i, label in enumerate(["Recall@32K", "NDCG@10"]):
            lo, hi = interval[:, i]
            print(f"| {name} | {label} | {diff[:, i].mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] |")


if __name__ == "__main__":
    main()
