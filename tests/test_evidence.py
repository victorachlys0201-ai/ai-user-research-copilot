from __future__ import annotations

import unittest

from src.evidence import validate_candidate_requirement, validate_quote
from src.models import RawCandidateRequirement


class EvidenceValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.transcript = (
            "访谈员：你遇到了什么问题？\n\n"
            "受访者：我每次会后都要手工整理任务。\n\n"
            "访谈员：还有吗？\n\n"
            "受访者：希望系统能提醒负责人。"
        )

    def test_valid_respondent_quote(self) -> None:
        result = validate_quote(self.transcript, "我每次会后都要手工整理任务。")
        self.assertEqual(result.status, "valid")
        self.assertEqual(result.speaker_role, "respondent")
        self.assertEqual(
            self.transcript[result.start_char : result.end_char],
            result.quote,
        )

    def test_interviewer_quote_is_blocked(self) -> None:
        result = validate_quote(self.transcript, "你遇到了什么问题？")
        self.assertEqual(result.status, "interviewer_quote")

    def test_missing_quote_is_blocked(self) -> None:
        result = validate_quote(self.transcript, "这是模型改写的内容。")
        self.assertEqual(result.status, "not_found")

    def test_duplicate_quote_is_ambiguous(self) -> None:
        transcript = "受访者：需要提醒。\n\n受访者：需要提醒。"
        result = validate_quote(transcript, "需要提醒。")
        self.assertEqual(result.status, "ambiguous")

    def test_invalid_evidence_blocks_requirement(self) -> None:
        raw = RawCandidateRequirement(
            description="希望系统自动提醒负责人",
            expression_type="explicit",
            evidence_quotes=["不存在的原文"],
            explanation="测试异常引用。",
        )
        result = validate_candidate_requirement(self.transcript, raw, 1)
        self.assertEqual(result.review_status, "blocked")


if __name__ == "__main__":
    unittest.main()

