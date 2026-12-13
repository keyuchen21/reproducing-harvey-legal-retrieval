"""Offline sanity checks for the published aggregates and required inputs."""
import hashlib
import json
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import sources
else:
    import sources


class MLEBTests(unittest.TestCase):
    def test_sources(self):
        tasks = sources.tasks_for("full")
        self.assertEqual(len(tasks), 12)
        self.assertEqual(len(sources.tasks_for("smoke")), 2)
        entries = list(sources.files(tasks))
        self.assertEqual(len(set(path for path, _, _ in entries)), 36 + 10)
        for path, url, digest in entries:
            self.assertTrue(path.is_relative_to(sources.LOCAL))
            self.assertRegex(url, r"^https://huggingface[.]co/[^ ]+/resolve/[0-9a-f]{40}/")
            self.assertRegex(digest, r"^[a-f0-9]{64}$")

    def test_reference_metrics(self):
        record = json.loads((sources.HERE / "reference.json").read_text(encoding="utf-8"))
        self.assertEqual(record["query_count"], 1271)
        self.assertFalse(record["smoke"])
        versions = [(t["name"], t["revision"]) for t in sources.tasks_for("full")]
        for label in ("base", "tuned"):
            result = record[label]
            rows = result["tasks"]
            self.assertEqual([(r["task"], r["revision"]) for r in rows], versions)
            self.assertEqual(sum(r["documents"] for r in rows), 7635)
            self.assertEqual(sum(r["queries"] for r in rows), record["query_count"])
            self.assertTrue(all(0 <= r["ndcg10"] <= 1 for r in rows))
            self.assertAlmostEqual(mean(r["ndcg10"] for r in rows), result["macro_ndcg10"])
            self.assertAlmostEqual(sum(r["ndcg10"] * r["queries"] for r in rows)
                                   / record["query_count"], result["micro_ndcg10"])

    def test_missing_and_changed_inputs_stop_offline(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            expected = hashlib.sha256(b"expected").hexdigest()
            with patch.object(sources, "files", return_value=[(path, "", expected)]), \
                    patch.object(sources.subprocess, "run", side_effect=AssertionError("Network")):
                with self.assertRaises(ValueError):
                    sources.check_sources([])
                path.write_bytes(b"unexpected")
                with self.assertRaises(ValueError):
                    sources.check_sources([])
                self.assertEqual(path.read_bytes(), b"unexpected")
