"""Tests for the offline two-question citation pilot."""

import re
import unittest

if __package__:
    from .score import citation_recall, read_rows, summarize
else:
    from score import citation_recall, read_rows, summarize


class CitationPilotTests(unittest.TestCase):
    def test_case_recall(self):
        self.assertEqual(citation_recall(["C01", "C02"], ["C02", "C02", "C03"]), 0.5)
        self.assertEqual(citation_recall(["C01"], []), 0)
        with self.assertRaises(ValueError):
            citation_recall([], ["C02"])

    def test_pilot(self):
        rows = read_rows()
        self.assertEqual(len(rows), 36)
        results = summarize(rows)
        self.assertEqual(len(results), 18)
        for (_, k, _), group in results.items():
            self.assertEqual(group["searches"], 1)
            self.assertAlmostEqual(group["citation_recall"], {3: 4/12, 6: 6/12, 10: 7/12}[k])
        self.assertEqual(results[1, 3, "base_base"]["total_tokens"], 2848)
        self.assertEqual(results[4, 10, "tuned_tuned"]["total_tokens"], 8967.5)

    def test_incomplete_or_invalid_run(self):
        rows = read_rows()
        for sample in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                summarize(sample)
        for field, value in [("matched_cases", "C99"), ("searches", "2"),
                             ("gold_cases", "C01 C03"), ("total_tokens", "0")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize([dict(rows[0], **{field: value}), *rows[1:]])

    def test_anonymized_data_schema(self):
        for row in read_rows():
            self.assertEqual(set(row), {
                "query", "system", "search_cap", "top_k", "searches", "total_tokens",
                "gold_cases", "matched_cases",
            })
            for field in ("gold_cases", "matched_cases"):
                self.assertTrue(all(re.fullmatch(r"C(?:0[1-9]|1[0-2])", code)
                                    for code in row[field].split()))
            for field in ("search_cap", "top_k", "searches", "total_tokens"):
                self.assertRegex(row[field], r"^[0-9]{1,4}$")


if __name__ == "__main__":
    unittest.main()
