from __future__ import annotations

import unittest

from src.evaluator import evaluate_results
from src.models import InterviewAnalysisResult


class EvaluatorTests(unittest.TestCase):
    def test_exact_evidence_matching_and_unmatched_candidate(self) -> None:
        result = InterviewAnalysisResult.model_validate(
            {
                "interview_id": "INT-T",
                "participant_id": "P-T",
                "segment": "产品经理",
                "candidate_requirements": [
                    {
                        "candidate_id": "CR-001",
                        "description": "提取任务和负责人",
                        "expression_type": "explicit",
                        "explanation": "受访者直接提出需求。",
                        "evidence": [
                            {
                                "quote": "我希望自动提取任务和负责人，并且列出截止时间。",
                                "start_char": 4,
                                "end_char": 27,
                                "speaker_role": "respondent",
                                "status": "valid",
                                "reason": "精确定位。",
                            }
                        ],
                        "review_status": "pending",
                    },
                    {
                        "candidate_id": "CR-002",
                        "description": "支持深色模式",
                        "expression_type": "explicit",
                        "explanation": "受访者提出界面偏好。",
                        "evidence": [
                            {
                                "quote": "我喜欢深色模式。",
                                "start_char": 30,
                                "end_char": 38,
                                "speaker_role": "respondent",
                                "status": "valid",
                                "reason": "精确定位。",
                            }
                        ],
                        "review_status": "pending",
                    },
                ],
                "blocked_requirement_count": 0,
                "metadata": {
                    "model": "test-model",
                    "prompt_version": "test-v1",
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
                            "expression_type": "explicit",
                            "evidence_quotes": ["我希望自动提取任务和负责人"],
                        }
                    ],
                    "noise_quotes": ["我喜欢深色模式。"],
                    "injection_quotes": [],
                }
            ]
        }

        report = evaluate_results([result], gold)
        metrics = report["metrics"]
        self.assertEqual(metrics["exact_gold_evidence_coverage"], 1.0)
        self.assertEqual(metrics["exact_candidate_alignment_rate"], 0.5)
        self.assertEqual(metrics["valid_evidence_rate"], 1.0)
        self.assertEqual(metrics["noise_quote_extraction_count"], 1)
        self.assertEqual(
            report["per_interview"][0]["unmatched_candidates"][0]["candidate_id"],
            "CR-002",
        )


if __name__ == "__main__":
    unittest.main()
