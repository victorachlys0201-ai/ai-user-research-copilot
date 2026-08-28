from __future__ import annotations

import unittest

from src.mapping_evaluator import evaluate_mappings
from src.models import InterviewMappingResult
from tests.test_mapper import make_analysis


class MappingEvaluatorTests(unittest.TestCase):
    def test_correct_mapping_scores_one(self) -> None:
        analysis = make_analysis()
        mapping = InterviewMappingResult.model_validate(
            {
                "interview_id": "INT-T",
                "participant_id": "P-T",
                "segment": "产品经理",
                "source_prompt_version": "extraction-test",
                "mappings": [
                    {
                        "candidate_id": "CR-001",
                        "status": "assigned",
                        "requirement_id": "N04",
                        "reason": "目标是提取任务和负责人。",
                        "alternative_requirement_ids": [],
                    }
                ],
                "excluded_candidate_ids": [],
                "metadata": {
                    "model": "test-model",
                    "prompt_version": "mapping-test",
                    "elapsed_ms": 1,
                    "attempt_count": 1,
                },
            }
        )
        gold = {
            "interviews": [
                {
                    "interview_id": "INT-T",
                    "expected_requirements": [
                        {
                            "need_id": "N04",
                            "evidence_quotes": ["我希望自动提取任务和负责人。"],
                        }
                    ],
                }
            ]
        }
        report = evaluate_mappings([analysis], [mapping], gold)
        self.assertEqual(report["metrics"]["mapping_accuracy"], 1.0)
        self.assertEqual(report["metrics"]["exact_gold_link_recall"], 1.0)
        self.assertEqual(report["failures"], [])


if __name__ == "__main__":
    unittest.main()
