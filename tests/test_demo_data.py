import unittest

from src.demo_data import (
    apply_pending_decisions,
    evaluation_metric_rows,
    find_cached_answer,
    load_demo_bundle,
    metric_value,
    pending_candidate_key,
    requirement_rows,
)


class DemoDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_demo_bundle()

    def test_bundle_contains_complete_demo(self) -> None:
        self.assertEqual(len(self.bundle["scenario_cards"]), 12)
        self.assertEqual(len(self.bundle["analyses"]), 12)
        self.assertEqual(len(self.bundle["mappings"]), 12)
        self.assertEqual(len(self.bundle["agent_runs"]), 24)

    def test_demo_upload_evidence_positions_are_exact(self) -> None:
        demo = self.bundle["demo_upload"]
        transcript = demo["transcript"]
        candidates = demo["analysis"]["candidate_requirements"]
        self.assertEqual(len(candidates), 4)
        for candidate in candidates:
            for evidence in candidate["evidence"]:
                self.assertEqual(
                    transcript[evidence["start_char"] : evidence["end_char"]],
                    evidence["quote"],
                )

    def test_requirement_rows_use_segment_denominator(self) -> None:
        rows = requirement_rows(self.bundle["library"], segment="产品经理")
        n04 = next(item for item in rows if item["需求ID"] == "N04")
        self.assertEqual(n04["独立用户数"], 2)
        self.assertAlmostEqual(n04["覆盖率"], 2 / 3)

    def test_cached_answer_requires_exact_question(self) -> None:
        runs = self.bundle["agent_runs"]
        question = runs["Q019"]["question"]
        self.assertEqual(find_cached_answer(runs, question)["question"], question)
        self.assertIsNone(find_cached_answer(runs, "不存在的演示问题"))

    def test_v2_core_metrics(self) -> None:
        report = self.bundle["agent_evaluation_v2"]
        self.assertEqual(metric_value(report, "mean_requirement_recall"), 1.0)
        self.assertEqual(metric_value(report, "rag_hit_at_3"), 1.0)

    def test_pending_assignment_recomputes_library(self) -> None:
        library = self.bundle["library"]
        candidate = library["unmatched_candidates"][0]
        requirement_id = candidate["alternative_requirement_ids"][0]
        original = next(
            item
            for item in library["requirements"]
            if item["requirement_id"] == requirement_id
        )
        updated = apply_pending_decisions(
            library,
            {
                pending_candidate_key(candidate): {
                    "action": "assigned",
                    "requirement_id": requirement_id,
                    "reason": "测试会话归入",
                }
            },
        )
        changed = next(
            item
            for item in updated["requirements"]
            if item["requirement_id"] == requirement_id
        )
        self.assertEqual(updated["unmatched_count"], library["unmatched_count"] - 1)
        self.assertEqual(changed["mention_count"], original["mention_count"] + 1)
        self.assertEqual(
            updated["assigned_mention_count"], library["assigned_mention_count"] + 1
        )

    def test_pending_rejection_does_not_increase_assigned_count(self) -> None:
        library = self.bundle["library"]
        candidate = library["unmatched_candidates"][0]
        updated = apply_pending_decisions(
            library,
            {pending_candidate_key(candidate): {"action": "rejected", "reason": "噪声"}},
        )
        self.assertEqual(updated["unmatched_count"], library["unmatched_count"] - 1)
        self.assertEqual(
            updated["assigned_mention_count"], library["assigned_mention_count"]
        )
        self.assertEqual(updated["session_decision_summary"]["rejected"], 1)

    def test_pending_assignment_rejects_unknown_requirement(self) -> None:
        candidate = self.bundle["library"]["unmatched_candidates"][0]
        with self.assertRaises(ValueError):
            apply_pending_decisions(
                self.bundle["library"],
                {
                    pending_candidate_key(candidate): {
                        "action": "assigned",
                        "requirement_id": "N99",
                    }
                },
            )

    def test_evaluation_dictionary_covers_all_displayed_metrics(self) -> None:
        rows = evaluation_metric_rows(self.bundle)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({item["指标"] for item in rows}), 12)


if __name__ == "__main__":
    unittest.main()
