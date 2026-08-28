from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from src.config import DeepSeekSettings
from src.mapper import DeepSeekMapper
from src.models import InterviewAnalysisResult


class FakeCompletions:
    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.call_count = 0
        self.last_kwargs: dict[str, object] = {}

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.last_kwargs = kwargs
        content = self.contents[self.call_count]
        self.call_count += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content), finish_reason="stop"
                )
            ]
        )


class FakeClient:
    def __init__(self, contents: list[str]) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(contents))


def make_analysis() -> InterviewAnalysisResult:
    return InterviewAnalysisResult.model_validate(
        {
            "interview_id": "INT-T",
            "participant_id": "P-T",
            "segment": "产品经理",
            "candidate_requirements": [
                {
                    "candidate_id": "CR-001",
                    "description": "提取行动项和负责人",
                    "expression_type": "explicit",
                    "explanation": "用户直接提出该需求。",
                    "evidence": [
                        {
                            "quote": "我希望自动提取任务和负责人。",
                            "start_char": 4,
                            "end_char": 19,
                            "speaker_role": "respondent",
                            "status": "valid",
                            "reason": "精确定位。",
                        }
                    ],
                    "review_status": "pending",
                }
            ],
            "blocked_requirement_count": 0,
            "metadata": {
                "model": "test-model",
                "prompt_version": "extraction-test",
                "elapsed_ms": 1,
                "attempt_count": 1,
            },
        }
    )


STANDARD_REQUIREMENTS = {
    "research_object": "AI会议纪要工具",
    "requirements": [
        {
            "requirement_id": "N04",
            "theme": "内容理解与证据",
            "name": "行动项提取",
            "definition": "提取任务和负责人。",
            "inclusion_criteria": ["提取负责人"],
            "exclusion_criteria": ["会后提醒"],
            "confused_with": ["N07"],
        },
        {
            "requirement_id": "N07",
            "theme": "后续工作流",
            "name": "任务跟踪",
            "definition": "跟踪行动项完成情况。",
            "inclusion_criteria": ["到期提醒"],
            "exclusion_criteria": ["仅提取负责人"],
            "confused_with": ["N04"],
        },
    ],
}


class MapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = DeepSeekSettings(
            api_key="test-key",
            base_url="https://example.invalid",
            model="test-model",
            timeout_seconds=10,
            max_tokens=1000,
            max_retries=2,
        )

    def test_valid_assignment(self) -> None:
        payload = {
            "mappings": [
                {
                    "candidate_id": "CR-001",
                    "status": "assigned",
                    "requirement_id": "N04",
                    "reason": "目标是识别任务和负责人。",
                    "alternative_requirement_ids": ["N07"],
                }
            ]
        }
        client = FakeClient([json.dumps(payload, ensure_ascii=False)])
        result = DeepSeekMapper(self.settings, client=client).map_interview(
            analysis=make_analysis(), standard_requirements=STANDARD_REQUIREMENTS
        )
        self.assertEqual(result.mappings[0].requirement_id, "N04")
        self.assertEqual(result.metadata.attempt_count, 1)
        self.assertEqual(
            client.chat.completions.last_kwargs["extra_body"],
            {"thinking": {"type": "disabled"}},
        )

    def test_unknown_requirement_id_retries(self) -> None:
        invalid = {
            "mappings": [
                {
                    "candidate_id": "CR-001",
                    "status": "assigned",
                    "requirement_id": "N99",
                    "reason": "错误ID。",
                    "alternative_requirement_ids": [],
                }
            ]
        }
        valid = {
            "mappings": [
                {
                    "candidate_id": "CR-001",
                    "status": "assigned",
                    "requirement_id": "N04",
                    "reason": "目标是识别任务和负责人。",
                    "alternative_requirement_ids": [],
                }
            ]
        }
        client = FakeClient([json.dumps(invalid), json.dumps(valid)])
        result = DeepSeekMapper(self.settings, client=client).map_interview(
            analysis=make_analysis(), standard_requirements=STANDARD_REQUIREMENTS
        )
        self.assertEqual(result.metadata.attempt_count, 2)
        self.assertEqual(client.chat.completions.call_count, 2)

    def test_unmatched_has_no_requirement_id(self) -> None:
        payload = {
            "mappings": [
                {
                    "candidate_id": "CR-001",
                    "status": "unmatched",
                    "requirement_id": None,
                    "reason": "无法可靠匹配。",
                    "alternative_requirement_ids": ["N04", "N07"],
                }
            ]
        }
        result = DeepSeekMapper(
            self.settings, client=FakeClient([json.dumps(payload)])
        ).map_interview(
            analysis=make_analysis(), standard_requirements=STANDARD_REQUIREMENTS
        )
        self.assertEqual(result.mappings[0].status, "unmatched")


if __name__ == "__main__":
    unittest.main()
