"""Metric edge cases and independent checks on the bundled traces."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import mean

import replay


class RetrievalTests(unittest.TestCase):
    def test_partially_visible_last_chunk(self):
        hits = [("A", 31999), ("B", 10), ("C", 100)]
        self.assertEqual(replay.score({"B": 2, "C": 1}, hits)[0], 0.5)
        self.assertEqual(replay.score({"B": 2}, hits, 31999)[0], 0)
        self.assertEqual(replay.score({"C": 2}, hits, 32010)[0], 1)

    def test_repeat_uses_budget_but_not_another_case_rank(self):
        hits = [("A", 24000), ("A", 8000), ("B", 500)]
        recall, ndcg = replay.score({"A": 1, "B": 2}, hits)
        self.assertEqual(recall, 0.5)
        self.assertAlmostEqual(ndcg, (1 + 2/math.log2(3))/(2 + 1/math.log2(3)))

    def test_unretrieved_relevant_case_is_in_denominator(self):
        recall, ndcg = replay.score({"A": 2, "Z": 1}, [("A", 5)])
        self.assertEqual(recall, 0.5)
        self.assertAlmostEqual(ndcg, 2/(2 + 1/math.log2(3)))

    def test_cutoffs(self):
        hits = [(str(i), 3) for i in range(101)]
        self.assertEqual(replay.score({"100": 2}, hits), (0, 0))
        self.assertEqual(replay.score({"10": 2}, hits), (1, 0))
        self.assertAlmostEqual(replay.score({"9": 2}, hits)[1], 1/math.log2(11))

    def test_input_rejected(self):
        for labels, hits in [({}, []), ({"A": 0}, []), ({"A": 1}, [("A", -5)])]:
            with self.assertRaises(ValueError):
                replay.score(labels, hits)

    def test_bundled_results(self):
        expected = json.loads((replay.ROOT / "results/summary.json").read_text())
        trace = replay.read_trace()
        self.assertEqual(len(trace), 99)
        self.assertEqual(sum(len(r.get("graded", {})) for r in trace), 19)
        for labeled, group, n in [(False, "full", 99), (True, "exploratory_4", 4)]:
            scores = replay.evaluate(trace, labeled)
            for system, rows in scores.items():
                self.assertEqual(len(rows), n)
                for col, val in zip(zip(*rows), expected[group][system]):
                    self.assertAlmostEqual(mean(col), val, places=12)

    def test_reject_changed_pool(self):
        row = replay.read_trace()[0]
        order = row["orders"]["base_base"]
        order[0] = len(row["chunks"])
        row["chunks"].append(["new", 10])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.jsonl"
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                replay.read_trace(path)
