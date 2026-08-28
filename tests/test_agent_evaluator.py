from __future__ import annotations

import unittest

from src.agent_evaluator import evaluate_agent_runs
from src.models import AgentPlan
from src.research_agent import ResearchAgent
from tests.agent_fixtures import LIBRARY
from tests.test_research_agent import FakeRouter


class AgentEvaluatorTests(unittest.TestCase):
    def test_route_statistics_and_rag_are_scored_separately(self) -> None:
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
                        "query": "行动项提取的人数和证据",
                        "requirement_ids": ["N04"],
                        "top_k": 3,
                    },
                ],
                "reasoning_summary": "需要人数和证据。",
            }
        )
        run = ResearchAgent(
            router=FakeRouter(plan), requirement_library=LIBRARY
        ).run("有多少人提到行动项提取？给出证据。")
        case = {
            "case_id": "Q-T",
            "question": run.question,
            "expected_route": "combined",
            "expected_tools": ["aggregate_requirements", "search_evidence"],
            "expected_requirement_ids": ["N04"],
            "expected_participant_ids": ["P-A", "P-B"],
            "expected_statistics": [
                {
                    "metric": "distinct_participants",
                    "requirement_id": "N04",
                    "value": 2,
                    "denominator": 3,
                }
            ],
        }
        report = evaluate_agent_runs([case], {"Q-T": run})
        metrics = report["metrics"]
        self.assertEqual(metrics["route_accuracy"], 1.0)
        self.assertEqual(metrics["tool_selection_accuracy"], 1.0)
        self.assertEqual(metrics["deterministic_statistic_accuracy"], 1.0)
        self.assertEqual(metrics["rag_hit_at_3"], 1.0)
        self.assertEqual(metrics["expected_participant_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
