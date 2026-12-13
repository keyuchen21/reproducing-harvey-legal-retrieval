"""Keep the tutorial's result tables in sync with the published data."""
import json
import unittest

import replay
from agent import score as agent


class ReadmeResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        markdown = (replay.ROOT / "README.md").read_text(encoding="utf-8")
        cls.tables = markdown.replace("**", "")
        cls.rows = {
            tuple(cell.strip() for cell in line.strip("|").split("|"))
            for line in cls.tables.splitlines() if line.startswith("|")
        }

    def assert_row(self, *cells):
        row = tuple(map(str, cells))
        self.assertIn(row, self.rows, f"Missing README row: {row}")

    def test_retrieval_tables(self):
        trace = replay.read_trace()
        for graded in (False, True):
            table = replay.table(replay.evaluate(trace, graded))
            self.assertIn(table, self.tables, f"Check the retrieval table (graded={graded})")

    def test_training_sizes(self):
        path = replay.ROOT / "results/diagnostics.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for run in data["delaware_checkpoints_99_fixed_base_reranker"]:
            metrics = []
            for system in ("dense", "tinybert"):
                scores = run[system]
                metrics.extend([f"{scores['source_hits_32k'] / 99:.1%}", f"{scores['ndcg10']:.3f}"])
            self.assert_row(f"{run['train_questions']:,}", run["updates"],
                            f"{run['top100_source_hits']}/99", *metrics)

    def test_mleb_tasks(self):
        path = replay.ROOT / "mleb/reference.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for base, tuned in zip(data["base"]["tasks"], data["tuned"]["tasks"], strict=True):
            self.assertEqual(base["task"], tuned["task"])
            a, b = base["ndcg10"], tuned["ndcg10"]
            self.assert_row(base["task"], base["queries"], f"{base['documents']:,}",
                            f"{a:.4f}", f"{b:.4f}", f"{b - a:+.4f}")

    def test_agent_settings(self):
        scores = agent.summarize(agent.read_rows())
        for cap, k in sorted({(cap, k) for cap, k, _ in scores}):
            runs = [scores[cap, k, system] for system in agent.SYSTEMS]
            # A single recall column is valid only while all three systems tie.
            recalls = {run["citation_recall"] for run in runs}
            self.assertEqual(len(recalls), 1)
            tokens = [f"{run['total_tokens']:,.1f}".removesuffix(".0") for run in runs]
            self.assert_row(cap, k, f"{recalls.pop():.1%}", *tokens)
