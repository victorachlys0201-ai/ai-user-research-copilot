from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from src.agent_router import DeepSeekAgentRouter
from src.config import DeepSeekSettings
from tests.agent_fixtures import LIBRARY


class FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content

    def create(self, **_: object) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.content),
                    finish_reason="stop",
                )
            ]
        )


class FakeClient:
    def __init__(self, content: str) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(content))


class AgentRouterTests(unittest.TestCase):
    def test_combined_plan_uses_readonly_tools_in_order(self) -> None:
        payload = {
            "route": "combined",
            "requirement_ids": ["N04"],
            "tool_calls": [
                {
                    "tool_name": "aggregate_requirements",
                    "operation": "requirement_counts",
                    "requirement_ids": ["N04"],
                    "segments": [],
                    "value": None,
                    "query": None,
                    "top_k": 3,
                },
                {
                    "tool_name": "search_evidence",
                    "operation": None,
                    "requirement_ids": ["N04"],
                    "segments": [],
                    "value": None,
                    "query": "有多少用户提到行动项？给出证据。",
                    "top_k": 6,
                },
            ],
            "reasoning_summary": "问题同时需要人数和原文证据。",
        }
        settings = DeepSeekSettings(
            api_key="test",
            base_url="https://example.invalid",
            model="test-model",
            timeout_seconds=10,
            max_tokens=1000,
            max_retries=1,
        )
        router = DeepSeekAgentRouter(
            settings, client=FakeClient(json.dumps(payload, ensure_ascii=False))
        )
        plan, attempts, _ = router.create_plan(
            question="有多少用户提到行动项？给出证据。",
            requirement_library=LIBRARY,
        )
        self.assertEqual(plan.route, "combined")
        self.assertEqual(
            [item.tool_name for item in plan.tool_calls],
            ["aggregate_requirements", "search_evidence"],
        )
        self.assertEqual(attempts, 1)


if __name__ == "__main__":
    unittest.main()
