import csv
import json
from pathlib import Path
import tempfile
import unittest
from delaware.corpus import read_input, read_candidates, blocked_cases
from delaware.review import POOL, FIELDS, adjudicated
from replay import read_trace


class Inputs(unittest.TestCase):
    def test_frozen_examples(self):
        train, test = [[json.loads(line) for line in read_input(name + ".jsonl").splitlines()]
                       for name in ("train", "test")]
        self.assertEqual((len(train), len(test)), (1000, 99))
        self.assertEqual(len({r["question_sha256"] for r in train + test}), 1099)
        self.assertEqual(len({r["case"] for r in train + test}), 1099)
        self.assertTrue({r["case"] for r in test} <= blocked_cases())
        self.assertTrue({r["case"] for r in train}.isdisjoint(blocked_cases()))
        self.assertTrue({r["evidence_sha256"] for r in train}.isdisjoint(r["evidence_sha256"] for r in test))
        groups = read_candidates()
        self.assertEqual(len(groups), 1000)
        self.assertTrue(all(len(g) == len(set(g)) == 9 for g in groups))

    def test_review_pool(self):
        trace = read_trace()
        pool = json.loads(POOL.read_text())
        self.assertEqual(sum(map(len, pool.values())), 2136)
        self.assertEqual(set(pool), {r["id"] for r in trace})
        for row in trace:
            expected = set(row["gold"])
            for order in row["orders"].values():
                cases = dict.fromkeys(row["chunks"][i][0] for i in order)
                expected.update(list(cases)[:10])
            actual = list(pool[row["id"]].values())
            self.assertEqual({r[0] for r in actual}, expected)
            self.assertEqual(len(actual), len(expected))

    def test_incomplete_and_complete_reviews(self):
        trace = [{"id": "q001"}]
        pool = {"q001": {"r001": ["c1", "100", [3]], "r002": ["c2", "101", [4]]}}
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "labels.csv"
            with file.open("w", newline="") as output:
                csv.writer(output).writerows([FIELDS, ["q001", "r001", 1, "reasons"]])
            with self.assertRaises(ValueError):
                adjudicated(file, pool, trace)
            with file.open("a", newline="") as output:
                csv.writer(output).writerow(["q001", "r002", 0, ""])
            self.assertEqual(adjudicated(file, pool, trace)[0]["graded"], {"c1": 1})
