"""Recalculate pilot citation recall and token use from anonymized matches."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean

DATA = Path(__file__).with_name("runs.csv")
SYSTEMS = ("base_base", "tuned_base", "tuned_tuned")
SETTINGS = tuple(product((1, 4), (3, 6, 10), SYSTEMS))
QUESTIONS = {"Q1", "Q2"}


def read_rows():
    with DATA.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def citation_recall(gold, cited):
    """Count distinct labeled cases cited, with equal weight for each case."""
    gold = set(gold)
    if not gold:
        raise ValueError("A question must have at least one labeled case")
    return len(gold.intersection(cited)) / len(gold)


def summarize(rows):
    # One observation per question within each system and search setting.
    groups = {setting: {} for setting in SETTINGS}
    labels = {}
    for row in rows:
        query = row["query"]
        cap = int(row["search_cap"])
        key = (cap, int(row["top_k"]), row["system"])
        if key not in groups or query not in QUESTIONS or query in groups[key]:
            raise ValueError("Unexpected setting, unknown question or duplicate run")
        tokens, searches = int(row["total_tokens"]), int(row["searches"])
        if tokens <= 0 or not 1 <= searches <= cap:
            raise ValueError("Invalid token or search count")
        gold = set(row["gold_cases"].split())
        matched = set(row["matched_cases"].split())
        if gold != labels.setdefault(query, gold) or not matched <= gold:
            raise ValueError("Inconsistent labels or an unknown matched case")
        groups[key][query] = (citation_recall(gold, matched), tokens, searches)

    results = {}
    for key, observations in groups.items():
        if set(observations) != QUESTIONS:
            raise ValueError(f"Incomplete pilot for {key}")
        recall, tokens, searches = zip(*observations.values())
        results[key] = {
            "citation_recall": mean(recall),
            "total_tokens": mean(tokens),
            "searches": mean(searches),
        }
    return results


def main():
    results = summarize(read_rows())
    print("| Search cap | Top k | Retriever | Citation recall | Tokens/query | Searches/query |")
    print("|---:|---:|---|---:|---:|---:|")
    for (cap, k, system), scores in results.items():
        print(f"| {cap} | {k} | {system} | {scores['citation_recall']:.1%} | "
              f"{scores['total_tokens']:,.1f} | {scores['searches']:.1f} |")


if __name__ == "__main__":
    main()
