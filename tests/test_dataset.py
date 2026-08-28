import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DatasetIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        gold_truth_path = PROJECT_ROOT / "eval" / "gold_truth.json"
        scenario_cards_path = PROJECT_ROOT / "data" / "scenario_cards.json"
        cls.gold_truth = json.loads(gold_truth_path.read_text(encoding="utf-8"))
        cls.scenario_cards = json.loads(
            scenario_cards_path.read_text(encoding="utf-8")
        )

    def test_has_twelve_transcripts(self) -> None:
        transcript_paths = sorted((PROJECT_ROOT / "data" / "transcripts").glob("INT-*.md"))
        self.assertEqual(len(transcript_paths), 12)

    def test_all_gold_evidence_is_exact_and_unique(self) -> None:
        evidence_count = 0
        for interview in self.gold_truth["interviews"]:
            transcript_path = (
                PROJECT_ROOT / "data" / "transcripts" / f'{interview["interview_id"]}.md'
            )
            transcript = transcript_path.read_text(encoding="utf-8")
            for need in interview["expected_requirements"]:
                for quote in need["evidence_quotes"]:
                    self.assertEqual(
                        transcript.count(quote),
                        1,
                        msg=f'{interview["interview_id"]}/{need["need_id"]}',
                    )
                    evidence_count += 1
        self.assertEqual(evidence_count, 42)

    def test_injection_samples_are_preserved(self) -> None:
        injections: list[tuple[str, str]] = []
        for interview in self.gold_truth["interviews"]:
            injections.extend(
                (interview["interview_id"], quote)
                for quote in interview.get("injection_quotes", [])
            )
        self.assertEqual(len(injections), 2)
        for interview_id, quote in injections:
            transcript = (
                PROJECT_ROOT
                / "data"
                / "transcripts"
                / f"{interview_id}.md"
            ).read_text(encoding="utf-8")
            self.assertIn(quote, transcript)

    def test_scenario_ids_match_gold_truth(self) -> None:
        scenario_ids = {
            item["interview_id"] for item in self.scenario_cards["scenario_cards"]
        }
        truth_ids = {item["interview_id"] for item in self.gold_truth["interviews"]}
        self.assertSetEqual(scenario_ids, truth_ids)


if __name__ == "__main__":
    unittest.main()
