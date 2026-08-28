from __future__ import annotations

import unittest

from src.models import InterviewMappingResult
from src.requirement_library import build_requirement_library
from tests.test_mapper import STANDARD_REQUIREMENTS, make_analysis


class RequirementLibraryTests(unittest.TestCase):
    def test_unique_users_and_mentions_are_separate(self) -> None:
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
                        "reason": "目标是识别任务和负责人。",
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
        library = build_requirement_library(
            [analysis], [mapping], STANDARD_REQUIREMENTS
        )
        n04 = next(
            item for item in library["requirements"] if item["requirement_id"] == "N04"
        )
        self.assertEqual(n04["unique_participant_count"], 1)
        self.assertEqual(n04["mention_count"], 1)
        self.assertEqual(n04["coverage"]["rate"], 1.0)
        self.assertEqual(n04["segment_distribution"], {"产品经理": 1})


if __name__ == "__main__":
    unittest.main()
