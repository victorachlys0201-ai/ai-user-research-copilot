from __future__ import annotations

import unittest

from src.config import DeepSeekSettings
from src.models import AgentPlan
from src.research_agent import ResearchAgent
from tests.agent_fixtures import LIBRARY


class FakeRouter:
    def __init__(self, plan: AgentPlan) -> None:
        self.plan = plan
        self.settings = DeepSeekSettings(
            api_key="test",
            base_url="https://example.invalid",
            model="test-model",
            timeout_seconds=10,
            max_tokens=1000,
            max_retries=1,
        )

    def create_plan(self, **_: object) -> tuple[AgentPlan, int, int]:
        return self.plan, 1, 1


class ResearchAgentTests(unittest.TestCase):
    def test_combined_plan_passes_ranked_ids_to_search(self) -> None:
        plan = AgentPlan.model_validate(
            {
                "route": "combined",
                "requirement_ids": [],
                "tool_calls": [
                    {
                        "tool_name": "aggregate_requirements",
                        "operation": "segment_top",
                        "segments": ["产品经理"],
                    },
                    {
                        "tool_name": "search_evidence",
                        "query": "产品经理最常见需求的证据",
                        "requirement_ids": [],
                        "top_k": 6,
                    },
                ],
                "reasoning_summary": "先统计并列需求，再检索证据。",
            }
        )
        result = ResearchAgent(
            router=FakeRouter(plan), requirement_library=LIBRARY
        ).run("产品经理最常见需求是什么？给出证据。")
        search_result = result.tool_results[1]
        self.assertEqual(search_result["requirement_ids"], ["N04", "N07"])
        self.assertIn("并列最高", result.answer)
        self.assertIn("检索到", result.answer)

    def test_combined_search_expands_top_k_from_statistics(self) -> None:
        plan = AgentPlan.model_validate(
            {
                "route": "combined",
                "requirement_ids": ["N04"],
                "tool_calls": [
                    {
                        "tool_name": "aggregate_requirements",
                        "operation": "requirement_counts",
                        "requirement_ids": ["N04"],
                    },
                    {
                        "tool_name": "search_evidence",
                        "query": "哪些用户提到了行动项？",
                        "requirement_ids": ["N04"],
                        "top_k": 1,
                    },
                ],
                "reasoning_summary": "先统计人数，再返回用户证据。",
            }
        )
        result = ResearchAgent(
            router=FakeRouter(plan), requirement_library=LIBRARY
        ).run("有多少用户提到行动项？他们怎么说？")
        self.assertEqual(result.tool_results[1]["top_k"], 2)
        self.assertEqual(len(result.tool_results[1]["items"]), 2)


if __name__ == "__main__":
    unittest.main()
