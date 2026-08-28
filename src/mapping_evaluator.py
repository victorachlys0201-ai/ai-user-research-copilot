"""基于精确真值证据评测需求归并。"""

from __future__ import annotations

from typing import Any

from .models import InterviewAnalysisResult, InterviewMappingResult


def evaluate_mappings(
    analyses: list[InterviewAnalysisResult],
    mappings: list[InterviewMappingResult],
    gold_truth: dict[str, Any],
) -> dict[str, Any]:
    gold_by_interview = {
        item["interview_id"]: item for item in gold_truth.get("interviews", [])
    }
    mapping_by_interview = {item.interview_id: item for item in mappings}
    evaluable_candidates = 0
    correct_candidate_mappings = 0
    exact_gold_links = 0
    correct_gold_links = 0
    assigned_total = 0
    unmatched_total = 0
    unlabeled_assigned = 0
    unlabeled_unmatched = 0
    failures: list[dict[str, Any]] = []
    unlabeled_decisions: list[dict[str, Any]] = []
    per_interview: list[dict[str, Any]] = []

    for analysis in analyses:
        gold = gold_by_interview.get(analysis.interview_id)
        mapping = mapping_by_interview.get(analysis.interview_id)
        if gold is None or mapping is None:
            continue
        decisions = {item.candidate_id: item for item in mapping.mappings}
        interview_correct = 0
        interview_evaluable = 0
        matched_gold_pairs: set[tuple[str, str]] = set()

        for candidate in analysis.candidate_requirements:
            decision = decisions.get(candidate.candidate_id)
            if decision is None:
                continue
            assigned_total += decision.status == "assigned"
            unmatched_total += decision.status == "unmatched"
            expected_ids: set[str] = set()
            for expected in gold.get("expected_requirements", []):
                if any(
                    evidence.status == "valid"
                    and (
                        gold_quote in evidence.quote
                        or evidence.quote in gold_quote
                    )
                    for gold_quote in expected.get("evidence_quotes", [])
                    for evidence in candidate.evidence
                ):
                    expected_ids.add(expected["need_id"])
                    matched_gold_pairs.add(
                        (expected["need_id"], candidate.candidate_id)
                    )

            if len(expected_ids) == 1:
                expected_id = next(iter(expected_ids))
                evaluable_candidates += 1
                interview_evaluable += 1
                if (
                    decision.status == "assigned"
                    and decision.requirement_id == expected_id
                ):
                    correct_candidate_mappings += 1
                    interview_correct += 1
                else:
                    failures.append(
                        {
                            "interview_id": analysis.interview_id,
                            "candidate_id": candidate.candidate_id,
                            "expected_requirement_id": expected_id,
                            "actual_status": decision.status,
                            "actual_requirement_id": decision.requirement_id,
                            "description": candidate.description,
                        }
                    )
            elif not expected_ids:
                if decision.status == "assigned":
                    unlabeled_assigned += 1
                else:
                    unlabeled_unmatched += 1
                unlabeled_decisions.append(
                    {
                        "interview_id": analysis.interview_id,
                        "candidate_id": candidate.candidate_id,
                        "description": candidate.description,
                        "actual_status": decision.status,
                        "actual_requirement_id": decision.requirement_id,
                        "reason": decision.reason,
                        "alternative_requirement_ids": (
                            decision.alternative_requirement_ids
                        ),
                    }
                )

        interview_gold_links = 0
        interview_correct_links = 0
        for expected in gold.get("expected_requirements", []):
            matching_candidate_ids = {
                candidate_id
                for need_id, candidate_id in matched_gold_pairs
                if need_id == expected["need_id"]
            }
            if not matching_candidate_ids:
                continue
            exact_gold_links += 1
            interview_gold_links += 1
            if any(
                decisions[candidate_id].status == "assigned"
                and decisions[candidate_id].requirement_id == expected["need_id"]
                for candidate_id in matching_candidate_ids
            ):
                correct_gold_links += 1
                interview_correct_links += 1

        per_interview.append(
            {
                "interview_id": analysis.interview_id,
                "evaluable_candidates": interview_evaluable,
                "correct_candidate_mappings": interview_correct,
                "exact_gold_links": interview_gold_links,
                "correct_gold_links": interview_correct_links,
            }
        )

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "evaluation_method": "exact_gold_evidence_mapping_v1",
        "metrics": {
            "mapping_accuracy": ratio(
                correct_candidate_mappings, evaluable_candidates
            ),
            "correct_candidate_mappings": correct_candidate_mappings,
            "evaluable_candidates": evaluable_candidates,
            "exact_gold_link_recall": ratio(correct_gold_links, exact_gold_links),
            "correct_gold_links": correct_gold_links,
            "exact_gold_links": exact_gold_links,
            "assigned_total": assigned_total,
            "unmatched_total": unmatched_total,
            "unlabeled_assigned_count": unlabeled_assigned,
            "unlabeled_unmatched_count": unlabeled_unmatched,
        },
        "failures": failures,
        "unlabeled_decisions": unlabeled_decisions,
        "per_interview": per_interview,
        "caveats": [
            "仅对能够通过预置原文证据唯一关联到标准需求的候选计算归并准确率。",
            "没有精确真值证据的额外候选不自动判对或判错，只报告assigned/unmatched数量。",
            "所有指标仅代表合成测试集，不外推至真实业务数据。",
        ],
    }


def render_mapping_evaluation_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]

    def percent(value: float | None) -> str:
        return "N/A" if value is None else f"{value * 100:.1f}%"

    lines = [
        "# AI用户研究 Copilot：需求归并评测",
        "",
        "> 本报告基于合成测试集，不代表真实业务效果。",
        "",
        f"- 归并准确率：{percent(metrics['mapping_accuracy'])} "
        f"({metrics['correct_candidate_mappings']}/{metrics['evaluable_candidates']})",
        f"- 精确真值关系保留率：{percent(metrics['exact_gold_link_recall'])} "
        f"({metrics['correct_gold_links']}/{metrics['exact_gold_links']})",
        f"- 已归并候选：{metrics['assigned_total']}条",
        f"- 待归类候选：{metrics['unmatched_total']}条",
        f"- 无精确标签且已归并：{metrics['unlabeled_assigned_count']}条",
        f"- 无精确标签且待归类：{metrics['unlabeled_unmatched_count']}条",
        "",
        "## 失败案例",
        "",
    ]
    if not report["failures"]:
        lines.append("当前精确可评测候选没有归并错误。")
    else:
        for item in report["failures"]:
            lines.extend(
                [
                    f"### {item['interview_id']} / {item['candidate_id']}",
                    "",
                    f"- 预期：{item['expected_requirement_id']}",
                    f"- 实际：{item['actual_status']} / "
                    f"{item['actual_requirement_id'] or '无'}",
                    f"- 候选：{item['description']}",
                    "",
                ]
            )
    lines.extend(
        ["## 无精确标签候选", ""]
    )
    for item in report["unlabeled_decisions"]:
        actual = (
            item["actual_requirement_id"]
            if item["actual_status"] == "assigned"
            else "待归类"
        )
        alternatives = ", ".join(item["alternative_requirement_ids"]) or "无"
        lines.extend(
            [
                f"### {item['interview_id']} / {item['candidate_id']} → {actual}",
                "",
                f"- 候选：{item['description']}",
                f"- 理由：{item['reason']}",
                f"- 备选：{alternatives}",
                "",
            ]
        )
    lines.extend(
        ["## 口径说明", "", *[f"- {item}" for item in report["caveats"]], ""]
    )
    return "\n".join(lines)
