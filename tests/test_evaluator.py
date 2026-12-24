"""检索评估指标测试。"""
from __future__ import annotations

import unittest

from evaluation.evaluator import evaluate_strategy, score_retrieval


class _Retriever:
    def search(self, *_args, **_kwargs):
        return [
            {"metadata": {"file": "policy-a.md"}, "chunk": "first"},
            {"metadata": {"file": "unrelated.md"}, "chunk": "second"},
        ]


class EvaluatorTests(unittest.TestCase):
    def test_score_retrieval_reports_recall_and_first_hit_rank(self):
        results = [
            {"metadata": {"file": "unrelated.md"}, "chunk": "first"},
            {"metadata": {"file": "policy-a.md"}, "chunk": "second"},
            {"metadata": {"file": "policy-b.md"}, "chunk": "third"},
        ]

        metrics = score_retrieval(results, ["policy-a.md", "policy-b.md"])

        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["hit_rank"], 2)

    def test_recall_at_k_counts_all_expected_sources(self):
        benchmark = [
            {
                "id": "q1",
                "question": "问题",
                "expected_sources": ["policy-a.md", "policy-b.md"],
                "expected_keywords": [],
            }
        ]

        result = evaluate_strategy(_Retriever(), benchmark, "baseline", top_k=2)

        self.assertEqual(result["recall_at_k"], 0.5)
        self.assertEqual(result["mrr"], 1.0)
        self.assertEqual(result["details"][0]["matched_sources"], ["policy-a.md"])


if __name__ == "__main__":
    unittest.main()
