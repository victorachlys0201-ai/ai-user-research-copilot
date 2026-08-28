from __future__ import annotations

import unittest

from src.models import AgentToolCall
from src.research_tools import ResearchTools
from tests.agent_fixtures import LIBRARY


class ResearchToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tools = ResearchTools(LIBRARY)

    def test_requirement_counts_are_deterministic(self) -> None:
        call = AgentToolCall(
            tool_name="aggregate_requirements",
            operation="requirement_counts",
            requirement_ids=["N04"],
        )
        item = self.tools.aggregate_requirements(call)["items"][0]
        self.assertEqual(item["distinct_participants"], 2)
        self.assertEqual(item["coverage_denominator"], 3)
        self.assertEqual(item["coverage_rate"], 0.6667)

    def test_segment_top_preserves_ties(self) -> None:
        call = AgentToolCall(
            tool_name="aggregate_requirements",
            operation="segment_top",
            segments=["产品经理"],
        )
        item = self.tools.aggregate_requirements(call)["items"][0]
        self.assertEqual(item["requirement_ids"], ["N04", "N07"])

    def test_local_retrieval_finds_follow_up_need(self) -> None:
        ranked = self.tools.rank_requirement_ids("记录下来以后还是没人跟进", top_k=1)
        self.assertEqual(ranked, ["N07"])
        call = AgentToolCall(
            tool_name="search_evidence",
            query="哪些人提到行动项没人跟进？",
            requirement_ids=["N07"],
            top_k=3,
        )
        result = self.tools.search_evidence(call)
        self.assertEqual({item["participant_id"] for item in result["items"]}, {"P-B", "P-C"})


if __name__ == "__main__":
    unittest.main()
