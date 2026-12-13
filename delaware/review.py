"""Create local review packets and score a completed, adjudicated case-label file.

The bundled pool contains locators only. No remote service or model is called.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import evaluate, read_trace, table

POOL = HERE / "inputs/review_pool.json"
FIELDS = ["question_id", "candidate_id", "grade", "reason"]


def build_pool(test, runs, trace, db):
    """Union of the first 10 distinct cases per system plus the known source."""
    import random

    pool = {}
    for q, item in zip(test, trace, strict=True):
        case = q["case"]
        aliases = {}
        entries = defaultdict(set)
        for name, order in item["orders"].items():
            seen = set()
            for idx, hit in zip(order, runs[name][case], strict=True):
                label = item["chunks"][idx][0]
                if label != aliases.setdefault(hit["case"], label):
                    raise ValueError("Inconsistent case mapping")
                if hit["case"] not in seen and len(seen) < 10:
                    seen.add(hit["case"])
                    entries[hit["case"]].add(hit["chunk"])
        key, = item["gold"]
        if aliases.setdefault(case, key) != key:
            raise ValueError("Unknown source")
        source = db.execute("SELECT id FROM chunks WHERE opinion=? AND start=?",
                            (str(q["opinion"]), q["start_token"])).fetchone()[0]
        entries[case].add(source)
        items = sorted(entries)
        random.Random("review-v1-" + item["id"]).shuffle(items)
        pool[item["id"]] = {f"r{i:03}": [aliases[c], c, sorted(entries[c])]
                            for i, c in enumerate(items, 1)}
    return pool


def write_packet(dest, pool, questions, con):
    """Keep the case mapping private to the scorer. Show no system, rank or source flag."""
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "labels.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for qid, candidates in pool.items():
            with (dest / f"{qid}.txt").open("x", encoding="utf-8") as page:
                print(questions[qid], file=page)
                for cid, (_, case, ids) in candidates.items():
                    writer.writerow([qid, cid, "", ""])
                    print(f"\n---- {cid} ----", file=page)
                    for idx in ids:
                        actual, text = con.execute("SELECT cluster,text FROM chunks WHERE id=?", (idx,)).fetchone()
                        if actual != case:
                            raise ValueError("Corpus version mismatch")
                        print(text, file=page)


def adjudicated(path, pool, trace):
    expected = {(q, c) for q, candidates in pool.items() for c in candidates}
    labels = {q: {} for q in pool}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            q, c = row["question_id"], row["candidate_id"]
            if (q, c) not in expected or row["grade"] not in ("0", "1", "2"):
                raise ValueError(f"Unexpected, repeated or ungraded pair {q}/{c}")
            expected.remove((q, c))
            if row["grade"] != "0":
                if not (row.get("reason") or "").strip():
                    raise ValueError(f"Missing reason for {q}/{c}")
                labels[q][pool[q][c][0]] = int(row["grade"])
    if expected or not all(labels.values()) or set(labels) != {t["id"] for t in trace}:
        raise ValueError("Complete all pairs and resolve queries without a relevant case before scoring")
    return [dict(t, graded=labels[t["id"]]) for t in trace]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="mode", required=True)
    packet = cmd.add_parser("packet")
    packet.add_argument("--limit", type=int, default=99)
    score = cmd.add_parser("score")
    score.add_argument("labels", type=Path)
    args = p.parse_args()
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    trace = read_trace()
    if args.mode == "packet":
        from corpus import WORK, connect, read_split
        if not 1 <= args.limit <= len(trace):
            p.error("Use --limit between 1 and 99")
        db = connect()
        questions = {t["id"]: q["question"] for t, q in zip(trace, read_split("test", db), strict=True)}
        target = WORK / f"review-{args.limit}"
        write_packet(target, dict(list(pool.items())[:args.limit]), questions, db)
        print("Local files written to", target)
    else:
        print(table(evaluate(adjudicated(args.labels, pool, trace), graded=True)))
