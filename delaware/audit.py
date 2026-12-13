"""Check the review pool against *reference* training cases, not a future retraining."""
import json
from collections import Counter
from corpus import INPUTS, connect, read_candidates, read_split


def main():
    con = connect()
    cases = [case for case, in con.execute("SELECT cluster FROM chunks ORDER BY id")]
    original = read_candidates()
    fitted = json.loads((INPUTS / "rerank-candidates.json").read_text())
    positives = {cases[group[0]] for group in original}
    negatives = {cases[i] for group in original + fitted for i in group[1:]}
    seen = positives | negatives
    test = {row["case"] for row in read_split("test", con)}
    graded = json.loads((INPUTS / "graded.json").read_text())
    labeled = {c for gold in graded.values() for c in gold}
    if seen & (test | labeled):
        raise ValueError("A known source or graded positive is a reference training case")
    pool = json.loads((INPUTS / "review_pool.json").read_text())
    counts = Counter(c for group in pool.values() for _, c, _ in group.values())
    print("Test sources and graded positives in training: 0")
    print("Review pairs:", counts.total(), "distinct cases:", len(counts))
    print("Pairs containing training positives:", sum(counts[c] for c in positives))
    print("Pairs containing any training case:", sum(counts[c] for c in seen))


if __name__ == "__main__":
    main()
