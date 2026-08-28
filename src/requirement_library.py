"""根据归并关系生成可确定性统计的需求库。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .models import InterviewAnalysisResult, InterviewMappingResult


def build_requirement_library(
    analyses: list[InterviewAnalysisResult],
    mappings: list[InterviewMappingResult],
    standard_requirements: dict[str, Any],
) -> dict[str, Any]:
    mapping_by_interview = {item.interview_id: item for item in mappings}
    if len(mapping_by_interview) != len(mappings):
        raise ValueError("存在重复访谈归并结果。")

    participant_ids = {item.participant_id for item in analyses}
    participant_total = len(participant_ids)
    participants_by_segment: dict[str, set[str]] = defaultdict(set)
    for analysis in analyses:
        participants_by_segment[analysis.segment].add(analysis.participant_id)
    library_items: dict[str, dict[str, Any]] = {}
    participant_sets: dict[str, set[str]] = defaultdict(set)
    segment_sets: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for requirement in standard_requirements.get("requirements", []):
        requirement_id = requirement["requirement_id"]
        library_items[requirement_id] = {
            "requirement_id": requirement_id,
            "theme": requirement["theme"],
            "name": requirement["name"],
            "definition": requirement["definition"],
            "unique_participant_count": 0,
            "mention_count": 0,
            "coverage": {
                "numerator": 0,
                "denominator": participant_total,
                "rate": 0.0,
            },
            "segment_distribution": {},
            "mentions": [],
        }

    unmatched: list[dict[str, Any]] = []
    assigned_count = 0

    for analysis in analyses:
        mapping = mapping_by_interview.get(analysis.interview_id)
        if mapping is None:
            raise ValueError(f"缺少{analysis.interview_id}的归并结果。")
        if mapping.participant_id != analysis.participant_id:
            raise ValueError(f"{analysis.interview_id}的受访者编号不一致。")
        candidates = {item.candidate_id: item for item in analysis.candidate_requirements}
        expected_mapped_ids = {
            item.candidate_id
            for item in analysis.candidate_requirements
            if item.review_status == "pending"
        }
        actual_mapped_ids = {item.candidate_id for item in mapping.mappings}
        if expected_mapped_ids != actual_mapped_ids:
            raise ValueError(f"{analysis.interview_id}的候选归并覆盖不完整。")
        expected_excluded_ids = set(candidates) - expected_mapped_ids
        if expected_excluded_ids != set(mapping.excluded_candidate_ids):
            raise ValueError(f"{analysis.interview_id}的排除候选列表不一致。")

        for decision in mapping.mappings:
            candidate = candidates.get(decision.candidate_id)
            if candidate is None:
                raise ValueError(
                    f"{analysis.interview_id}不存在候选{decision.candidate_id}。"
                )
            mention = {
                "interview_id": analysis.interview_id,
                "participant_id": analysis.participant_id,
                "segment": analysis.segment,
                "candidate_id": candidate.candidate_id,
                "candidate_description": candidate.description,
                "review_basis": "synthetic_demo_auto_accept",
                "mapping_reason": decision.reason,
                "evidence": [item.model_dump(mode="json") for item in candidate.evidence],
            }
            if decision.status == "assigned":
                requirement_id = decision.requirement_id
                if requirement_id not in library_items:
                    raise ValueError(f"标准需求{requirement_id}不存在。")
                library_items[requirement_id]["mentions"].append(mention)
                participant_sets[requirement_id].add(analysis.participant_id)
                segment_sets[requirement_id][analysis.segment].add(
                    analysis.participant_id
                )
                assigned_count += 1
            else:
                unmatched.append(
                    {
                        **mention,
                        "unmatched_reason": decision.reason,
                        "alternative_requirement_ids": (
                            decision.alternative_requirement_ids
                        ),
                    }
                )

    for requirement_id, item in library_items.items():
        unique_count = len(participant_sets[requirement_id])
        item["unique_participant_count"] = unique_count
        item["mention_count"] = len(item["mentions"])
        item["coverage"] = {
            "numerator": unique_count,
            "denominator": participant_total,
            "rate": round(unique_count / participant_total, 4)
            if participant_total
            else 0.0,
        }
        item["segment_distribution"] = {
            segment: len(participants)
            for segment, participants in sorted(segment_sets[requirement_id].items())
        }

    return {
        "version": "1.0",
        "data_origin": "synthetic_demo",
        "review_policy": (
            "为验证后端闭环，暂将证据有效的待审核候选视为demo已确认；"
            "正式产品必须由用户确认、修改或驳回。"
        ),
        "participant_count": participant_total,
        "segment_participant_counts": {
            segment: len(participants)
            for segment, participants in sorted(participants_by_segment.items())
        },
        "interview_count": len(analyses),
        "assigned_mention_count": assigned_count,
        "unmatched_count": len(unmatched),
        "requirements": list(library_items.values()),
        "unmatched_candidates": unmatched,
    }


def render_requirement_library_markdown(library: dict[str, Any]) -> str:
    lines = [
        "# AI用户研究 Copilot：标准需求库",
        "",
        "> 数据来源：合成演示数据。当前使用demo自动确认策略验证后端闭环，"
        "不代表真实用户审核结果。",
        "",
        f"- 访谈数：{library['interview_count']}",
        f"- 独立受访者数：{library['participant_count']}",
        f"- 已归并提及数：{library['assigned_mention_count']}",
        f"- 待归类候选数：{library['unmatched_count']}",
        "",
        "| ID | 标准需求 | 主题 | 独立用户数 | 提及数 | 覆盖率 | 分群分布 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for item in library["requirements"]:
        coverage = item["coverage"]
        segments = "；".join(
            f"{segment}{count}人"
            for segment, count in item["segment_distribution"].items()
        ) or "—"
        lines.append(
            f"| {item['requirement_id']} | {item['name']} | {item['theme']} | "
            f"{item['unique_participant_count']} | {item['mention_count']} | "
            f"{coverage['numerator']}/{coverage['denominator']}，"
            f"{coverage['rate'] * 100:.1f}% | {segments} |"
        )
    lines.extend(["", "## 待归类", ""])
    if not library["unmatched_candidates"]:
        lines.append("当前没有待归类候选。")
    else:
        for item in library["unmatched_candidates"]:
            alternatives = ", ".join(item["alternative_requirement_ids"]) or "无"
            lines.extend(
                [
                    f"### {item['interview_id']} / {item['candidate_id']}",
                    "",
                    f"- 候选：{item['candidate_description']}",
                    f"- 原因：{item['unmatched_reason']}",
                    f"- 易混淆需求：{alternatives}",
                    "",
                ]
            )
    return "\n".join(lines)
