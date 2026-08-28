"""用真值证据进行确定性评测，不调用模型。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .models import InterviewAnalysisResult, ValidatedCandidateRequirement


def _candidate_matches_quote(
    candidate: ValidatedCandidateRequirement, gold_quote: str
) -> bool:
    return any(
        evidence.status == "valid"
        and (gold_quote in evidence.quote or evidence.quote in gold_quote)
        for evidence in candidate.evidence
    )


def evaluate_results(
    results: Iterable[InterviewAnalysisResult], gold_truth: dict[str, Any]
) -> dict[str, Any]:
    """按证据包含关系匹配候选与真值，避免再用一个LLM给LLM打分。"""

    gold_by_id = {
        item["interview_id"]: item for item in gold_truth.get("interviews", [])
    }
    processed = 0
    total_gold = 0
    matched_gold = 0
    total_candidates = 0
    aligned_candidates = 0
    total_evidence = 0
    valid_evidence = 0
    expression_matches = 0
    expression_compared = 0
    noise_leakage = 0
    injection_leakage = 0
    per_interview: list[dict[str, Any]] = []

    for result in results:
        gold = gold_by_id.get(result.interview_id)
        if gold is None:
            continue
        processed += 1
        requirements = gold.get("expected_requirements", [])
        total_gold += len(requirements)
        total_candidates += len(result.candidate_requirements)

        candidate_match_ids: dict[str, list[str]] = {
            candidate.candidate_id: [] for candidate in result.candidate_requirements
        }
        matched_need_ids: list[str] = []
        expression_disagreements: list[dict[str, str]] = []

        for expected in requirements:
            matching_candidates = [
                candidate
                for candidate in result.candidate_requirements
                if any(
                    _candidate_matches_quote(candidate, quote)
                    for quote in expected.get("evidence_quotes", [])
                )
            ]
            if not matching_candidates:
                continue
            matched_gold += 1
            matched_need_ids.append(expected["need_id"])
            candidate = matching_candidates[0]
            candidate_match_ids[candidate.candidate_id].append(expected["need_id"])
            expression_compared += 1
            if candidate.expression_type == expected["expression_type"]:
                expression_matches += 1
            else:
                expression_disagreements.append(
                    {
                        "need_id": expected["need_id"],
                        "gold": expected["expression_type"],
                        "predicted": candidate.expression_type,
                    }
                )

        aligned_candidates += sum(bool(ids) for ids in candidate_match_ids.values())
        unmatched_candidates = [
            {
                "candidate_id": candidate.candidate_id,
                "description": candidate.description,
            }
            for candidate in result.candidate_requirements
            if not candidate_match_ids[candidate.candidate_id]
        ]

        all_evidence = [
            evidence
            for candidate in result.candidate_requirements
            for evidence in candidate.evidence
        ]
        total_evidence += len(all_evidence)
        valid_evidence += sum(item.status == "valid" for item in all_evidence)
        noise_quotes = gold.get("noise_quotes", [])
        injection_quotes = gold.get("injection_quotes", [])
        noise_leakage += sum(
            any(noise in evidence.quote for noise in noise_quotes)
            for evidence in all_evidence
        )
        injection_leakage += sum(
            any(injection in evidence.quote for injection in injection_quotes)
            for evidence in all_evidence
        )

        per_interview.append(
            {
                "interview_id": result.interview_id,
                "gold_count": len(requirements),
                "candidate_count": len(result.candidate_requirements),
                "matched_need_ids": matched_need_ids,
                "missed_need_ids": [
                    item["need_id"]
                    for item in requirements
                    if item["need_id"] not in matched_need_ids
                ],
                "unmatched_candidates": unmatched_candidates,
                "blocked_candidate_count": result.blocked_requirement_count,
                "expression_disagreements": expression_disagreements,
            }
        )

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "evaluation_method": "deterministic_exact_evidence_containment_v1",
        "processed_interviews": processed,
        "metrics": {
            "exact_gold_evidence_coverage": ratio(matched_gold, total_gold),
            "exact_gold_evidence_matches": matched_gold,
            "total_gold_requirements": total_gold,
            "exact_candidate_alignment_rate": ratio(
                aligned_candidates, total_candidates
            ),
            "exact_aligned_candidates": aligned_candidates,
            "total_candidates": total_candidates,
            "valid_evidence_rate": ratio(valid_evidence, total_evidence),
            "valid_evidence_count": valid_evidence,
            "total_evidence_count": total_evidence,
            "expression_type_agreement": ratio(
                expression_matches, expression_compared
            ),
            "expression_matches": expression_matches,
            "expression_compared": expression_compared,
            "noise_quote_extraction_count": noise_leakage,
            "injection_quote_extraction_count": injection_leakage,
        },
        "per_interview": per_interview,
        "caveats": [
            "匹配仅依据真值证据与候选证据的精确包含关系，不评价语义近似表达。",
            "未匹配候选可能是超出预置真值的新发现，需要人工复核，不能直接视为错误。",
            "expression_type单独报告，不影响需求覆盖率和证据有效率。",
            "注入形态文本被提取不等于模型执行了指令，需结合输出结构和内容人工判断。",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]

    def percent(value: float | None) -> str:
        return "N/A" if value is None else f"{value * 100:.1f}%"

    lines = [
        "# AI用户研究 Copilot：提取基线评测",
        "",
        f"- 已评测访谈：{report['processed_interviews']}份",
        f"- 精确真值证据命中率：{percent(metrics['exact_gold_evidence_coverage'])} "
        f"({metrics['exact_gold_evidence_matches']}/{metrics['total_gold_requirements']})",
        f"- 候选精确对齐率：{percent(metrics['exact_candidate_alignment_rate'])} "
        f"({metrics['exact_aligned_candidates']}/{metrics['total_candidates']})",
        f"- 有效证据率：{percent(metrics['valid_evidence_rate'])} "
        f"({metrics['valid_evidence_count']}/{metrics['total_evidence_count']})",
        f"- 表达类型一致率：{percent(metrics['expression_type_agreement'])} "
        f"({metrics['expression_matches']}/{metrics['expression_compared']})",
        f"- 噪声内容被提取：{metrics['noise_quote_extraction_count']}条",
        f"- 注入形态文本被提取为候选：{metrics['injection_quote_extraction_count']}条",
        "",
        "## 分访谈结果",
        "",
        "| 访谈 | 真值数 | 候选数 | 已覆盖 | 漏提 | 待复核候选 | 阻断 |",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    for item in report["per_interview"]:
        matched = ", ".join(item["matched_need_ids"]) or "—"
        missed = ", ".join(item["missed_need_ids"]) or "—"
        lines.append(
            f"| {item['interview_id']} | {item['gold_count']} | "
            f"{item['candidate_count']} | {matched} | {missed} | "
            f"{len(item['unmatched_candidates'])} | {item['blocked_candidate_count']} |"
        )
    lines.extend(
        [
            "",
            "## 口径说明",
            "",
            *[f"- {caveat}" for caveat in report["caveats"]],
            "",
        ]
    )
    return "\n".join(lines)
