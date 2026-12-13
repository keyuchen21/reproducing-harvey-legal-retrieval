"""Recompute the Delaware retrieval tables using the Python standard library."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TRACE = ROOT / "results" / "delaware.jsonl"
SYSTEMS = {
    "base_only": ("MiniLM-L6-v2, base", "None"),
    "tuned_only": ("MiniLM-L6-v2, fine-tuned", "None"),
    "base_base": ("MiniLM-L6-v2, base", "TinyBERT-L2, base"),
    "tuned_base": ("MiniLM-L6-v2, fine-tuned", "TinyBERT-L2, base"),
    "tuned_tuned": ("MiniLM-L6-v2, fine-tuned", "TinyBERT-L2, fine-tuned"),
}


def dcg(gains):
    return sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains[:10]))


def score(gold, chunks, budget=32000):
    """Consume tokens per chunk, but count each case once at its first rank."""
    if not gold or any(type(g) is not int or g not in (1, 2) for g in gold.values()):
        raise ValueError("Use at least one labeled case with integer grade 1 or 2")
    if type(budget) is not int or budget <= 0:
        raise ValueError("Expected a positive token budget")
    used, visible, distinct = 0, set(), {}
    for case, length in chunks[:100]:
        if type(length) is not int or length <= 0:
            raise ValueError("Expected a positive token count")
        # Our convention: a partially visible last chunk exposes its case.
        if used < budget:
            visible.add(case)
        used += length
        distinct.setdefault(case, gold.get(case, 0))
    recall = len(visible.intersection(gold)) / len(gold)
    ndcg = dcg(list(distinct.values())) / dcg(sorted(gold.values(), reverse=True))
    return recall, ndcg


def read_trace(path=TRACE):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    ids = [r["id"] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Missing or repeated question ID")
    for row in rows:
        chunks = row["chunks"]
        ranks = row["orders"]
        if set(ranks) != set(SYSTEMS):
            raise ValueError("Each question needs all five runs")
        for name, order in ranks.items():
            if (len(order) != 100 or len(set(order)) != 100 or
                    any(type(i) is not int or not 0 <= i < len(chunks) for i in order)):
                raise ValueError("Each order must reference 100 unique chunks")
            dense = "base_only" if name.startswith("base") else "tuned_only"
            if set(order) != set(ranks[dense]):
                raise ValueError("The reranker changed the candidate pool")
    return rows


def evaluate(rows, graded=False, budget=32000):
    labels = "graded" if graded else "gold"
    selected = [r for r in rows if r.get(labels)]
    if not selected:
        raise ValueError("No questions with the requested labels")
    return {
        name: [score(row[labels], [row["chunks"][i] for i in row["orders"][name]], budget)
               for row in selected]
        for name in SYSTEMS
    }


def table(scores, budget=32000):
    label = "32K" if budget == 32000 else f"{budget:,}"
    lines = [f"| Embedder | Reranker | Recall@{label} tokens | NDCG@10 |",
             "|---|---|---:|---:|"]
    for name, (enc, rank) in SYSTEMS.items():
        recall, ndcg = zip(*scores[name])
        lines.append(f"| {enc} | {rank} | {mean(recall):.1%} | {mean(ndcg):.3f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--graded", action="store_true", help="Restrict to the four machine-graded queries")
    parser.add_argument("--budget", type=int, default=32000, help="Only changes Recall")
    args = parser.parse_args()
    rows = read_trace(args.trace)
    scores = evaluate(rows, args.graded, args.budget)
    labels = "machine-graded, exploratory" if args.graded else "one known source per question"
    print(f"Delaware, {len(scores['base_only'])} questions, {labels}\n")
    print(table(scores, args.budget))


if __name__ == "__main__":
    main()
