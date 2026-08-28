from __future__ import annotations

import unittest

from pydantic import ValidationError

from src.models import RawInterviewExtraction


class ModelValidationTests(unittest.TestCase):
    def test_valid_empty_result(self) -> None:
        result = RawInterviewExtraction.model_validate({"candidate_requirements": []})
        self.assertEqual(result.candidate_requirements, [])

    def test_extra_fields_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            RawInterviewExtraction.model_validate(
                {"candidate_requirements": [], "unexpected": "value"}
            )

    def test_empty_evidence_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            RawInterviewExtraction.model_validate(
                {
                    "candidate_requirements": [
                        {
                            "description": "希望自动整理行动项",
                            "expression_type": "explicit",
                            "evidence_quotes": [],
                            "explanation": "受访者明确提出需求。",
                        }
                    ]
                }
            )


if __name__ == "__main__":
    unittest.main()

