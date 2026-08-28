"""为Streamlit演示界面提供只读数据访问与展示口径。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_json(relative_path: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative_path
    return json.loads(path.read_text(encoding="utf-8"))


def load_demo_bundle() -> dict[str, Any]:
    scenarios = load_json("data/scenario_cards.json")
    library = load_json("outputs/requirement_library.json")
    analyses = {
        card["interview_id"]: load_json(
            f"outputs/{card['interview_id']}.analysis.json"
        )
        for card in scenarios["scenario_cards"]
    }
    agent_runs = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((PROJECT_ROOT / "outputs/agent_runs_v2").glob("Q*.json"))
    }
    mappings = {
        card["interview_id"]: load_json(
            f"outputs/mappings_v2/{card['interview_id']}.mapping.json"
        )
        for card in scenarios["scenario_cards"]
    }
    sample_path = PROJECT_ROOT / "data/demo_upload/DEMO-001_产品经理.md"
    sample_raw = sample_path.read_text(encoding="utf-8")
    _, sample_transcript = sample_raw.split("## 逐字稿", maxsplit=1)
    return {
        "project": scenarios["project"],
        "scenario_cards": scenarios["scenario_cards"],
        "library": library,
        "analyses": analyses,
        "mappings": mappings,
        "agent_runs": agent_runs,
        "demo_upload": {
            "path": sample_path,
            "transcript": sample_transcript.strip(),
            "analysis": load_json("data/demo_upload/DEMO-001.analysis.json"),
            "requirement_ids": {
                "CR-001": "N04",
                "CR-002": "N05",
                "CR-003": "N07",
                "CR-004": "N08",
            },
        },
        "extraction_evaluation": load_json("outputs/evaluation_report.json"),
        "mapping_evaluation": load_json("outputs/mapping_evaluation_v2.json"),
        "agent_evaluation_v1": load_json("outputs/agent_evaluation_v1.json"),
        "agent_evaluation_v2": load_json("outputs/agent_evaluation_v2.json"),
    }


def requirement_rows(
    library: dict[str, Any], *, segment: str | None = None, theme: str | None = None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    denominator = (
        library["segment_participant_counts"].get(segment, 0)
        if segment
        else library["participant_count"]
    )
    for requirement in library["requirements"]:
        if theme and requirement["theme"] != theme:
            continue
        participant_count = (
            requirement["segment_distribution"].get(segment, 0)
            if segment
            else requirement["unique_participant_count"]
        )
        mention_count = sum(
            1
            for mention in requirement["mentions"]
            if not segment or mention["segment"] == segment
        )
        rows.append(
            {
                "需求ID": requirement["requirement_id"],
                "标准需求": requirement["name"],
                "主题": requirement["theme"],
                "独立用户数": participant_count,
                "提及数": mention_count,
                "覆盖率": participant_count / denominator if denominator else 0.0,
            }
        )
    return sorted(
        rows,
        key=lambda item: (-item["独立用户数"], -item["提及数"], item["需求ID"]),
    )


def find_cached_answer(
    agent_runs: dict[str, dict[str, Any]], question: str
) -> dict[str, Any] | None:
    normalized = question.strip()
    return next(
        (
            result
            for result in agent_runs.values()
            if result.get("question", "").strip() == normalized
        ),
        None,
    )


def metric_value(report: dict[str, Any], key: str) -> float:
    value = report.get("metrics", {}).get(key)
    if value is None:
        raise KeyError(f"评测报告缺少指标：{key}")
    return float(value)


def pending_candidate_key(candidate: dict[str, Any]) -> str:
    return f"{candidate['interview_id']}:{candidate['candidate_id']}"


def apply_pending_decisions(
    library: dict[str, Any], decisions: dict[str, dict[str, str]]
) -> dict[str, Any]:
    """将会话级待归类决策应用到需求库副本，并重新计算全部统计。"""

    updated = deepcopy(library)
    requirements = {
        item["requirement_id"]: item for item in updated["requirements"]
    }
    allowed_actions = {"assigned", "rejected", "retained"}
    remaining: list[dict[str, Any]] = []
    assigned_count = 0
    rejected_count = 0

    for candidate in updated["unmatched_candidates"]:
        decision = decisions.get(pending_candidate_key(candidate))
        if not decision or decision.get("action") == "retained":
            remaining.append(candidate)
            continue
        action = decision.get("action")
        if action not in allowed_actions:
            raise ValueError(f"不支持的待归类操作：{action}")
        if action == "rejected":
            rejected_count += 1
            continue

        requirement_id = decision.get("requirement_id", "")
        if requirement_id not in requirements:
            raise ValueError(f"不存在的标准需求ID：{requirement_id}")
        mention = {
            key: value
            for key, value in candidate.items()
            if key not in {"unmatched_reason", "alternative_requirement_ids"}
        }
        mention["review_basis"] = "session_manual_assignment"
        mention["mapping_reason"] = decision.get(
            "reason", "用户在当前会话中手动归入该标准需求。"
        )
        requirements[requirement_id]["mentions"].append(mention)
        assigned_count += 1

    for requirement in updated["requirements"]:
        mentions = requirement["mentions"]
        participants = {item["participant_id"] for item in mentions}
        by_segment: dict[str, set[str]] = {}
        for mention in mentions:
            by_segment.setdefault(mention["segment"], set()).add(
                mention["participant_id"]
            )
        unique_count = len(participants)
        denominator = updated["participant_count"]
        requirement["unique_participant_count"] = unique_count
        requirement["mention_count"] = len(mentions)
        requirement["coverage"] = {
            "numerator": unique_count,
            "denominator": denominator,
            "rate": round(unique_count / denominator, 4) if denominator else 0.0,
        }
        requirement["segment_distribution"] = {
            segment: len(participant_ids)
            for segment, participant_ids in sorted(by_segment.items())
        }

    updated["unmatched_candidates"] = remaining
    updated["unmatched_count"] = len(remaining)
    updated["assigned_mention_count"] = sum(
        item["mention_count"] for item in updated["requirements"]
    )
    updated["session_decision_summary"] = {
        "assigned": assigned_count,
        "rejected": rejected_count,
        "remaining": len(remaining),
    }
    return updated


def evaluation_metric_rows(bundle: dict[str, Any]) -> list[dict[str, str]]:
    extraction = bundle["extraction_evaluation"]["metrics"]
    mapping = bundle["mapping_evaluation"]["metrics"]
    agent = bundle["agent_evaluation_v2"]["metrics"]

    def result(value: float, numerator: int, denominator: int) -> str:
        return f"{value:.1%}（{numerator}/{denominator}）"

    return [
        {
            "模块": "需求提取",
            "指标": "精确真值证据覆盖率",
            "含义": "预设需求是否至少被一条候选证据覆盖",
            "计算方法": "被候选证据精确命中的预设需求数 ÷ 预设需求总数",
            "V2结果": result(
                extraction["exact_gold_evidence_coverage"],
                extraction["exact_gold_evidence_matches"],
                extraction["total_gold_requirements"],
            ),
        },
        {
            "模块": "需求提取",
            "指标": "候选精确对齐率",
            "含义": "候选能否通过原文与预设需求建立精确关系；未对齐不等于错误",
            "计算方法": "存在精确真值证据关系的候选数 ÷ 全部候选数",
            "V2结果": result(
                extraction["exact_candidate_alignment_rate"],
                extraction["exact_aligned_candidates"],
                extraction["total_candidates"],
            ),
        },
        {
            "模块": "需求提取",
            "指标": "有效证据率",
            "含义": "引用能否在对应受访者原文中连续、精确定位",
            "计算方法": "通过原文定位校验的引用数 ÷ 全部引用数",
            "V2结果": result(
                extraction["valid_evidence_rate"],
                extraction["valid_evidence_count"],
                extraction["total_evidence_count"],
            ),
        },
        {
            "模块": "需求提取",
            "指标": "表达类型一致率",
            "含义": "AI判断的显性、隐性或混合表达是否与预设类型一致",
            "计算方法": "表达类型一致的候选数 ÷ 可比较候选数",
            "V2结果": result(
                extraction["expression_type_agreement"],
                extraction["expression_matches"],
                extraction["expression_compared"],
            ),
        },
        {
            "模块": "需求归并",
            "指标": "可评测候选归并准确率",
            "含义": "具有唯一真值标签的候选是否归入正确标准需求",
            "计算方法": "正确归并候选数 ÷ 具有唯一真值标签的候选数",
            "V2结果": result(
                mapping["mapping_accuracy"],
                mapping["correct_candidate_mappings"],
                mapping["evaluable_candidates"],
            ),
        },
        {
            "模块": "需求归并",
            "指标": "精确真值关系保留率",
            "含义": "提取阶段命中的预设需求是否在归并后仍被正确保留",
            "计算方法": "归并后仍正确的真值关系数 ÷ 提取阶段可建立的真值关系数",
            "V2结果": result(
                mapping["exact_gold_link_recall"],
                mapping["correct_gold_links"],
                mapping["exact_gold_links"],
            ),
        },
        {
            "模块": "Agent问答",
            "指标": "处理方式选择准确率",
            "含义": "Agent是否选择正确的直接回答、检索、统计或组合路径",
            "计算方法": "实际路由与预期路由完全相同的问题数 ÷ 24",
            "V2结果": result(agent["route_accuracy"], agent["route_correct"], 24),
        },
        {
            "模块": "Agent问答",
            "指标": "工具选择准确率",
            "含义": "工具名称和调用顺序是否与预期完全一致",
            "计算方法": "工具序列完全正确的问题数 ÷ 24",
            "V2结果": result(
                agent["tool_selection_accuracy"], agent["tool_correct"], 24
            ),
        },
        {
            "模块": "Agent问答",
            "指标": "平均需求ID召回率",
            "含义": "回答涉及的标准需求是否覆盖问题预期需求",
            "计算方法": "对含预期需求ID的问题分别计算召回率，再取宏平均",
            "V2结果": f"{agent['mean_requirement_recall']:.1%}（{agent['requirement_case_count']}题）",
        },
        {
            "模块": "Agent问答",
            "指标": "确定性统计准确率",
            "含义": "人数、分母、排名和分群结果是否与需求库精确一致",
            "计算方法": "所有字段均精确匹配的统计断言数 ÷ 统计断言总数",
            "V2结果": result(
                agent["deterministic_statistic_accuracy"],
                agent["statistic_correct"],
                agent["statistic_total"],
            ),
        },
        {
            "模块": "Agent问答",
            "指标": "RAG Hit@3",
            "含义": "前三条检索证据是否包含至少一个预期需求",
            "计算方法": "前三条命中预期需求ID的检索问题数 ÷ 需检索问题数",
            "V2结果": result(
                agent["rag_hit_at_3"], agent["rag_hit_count"], agent["rag_case_total"]
            ),
        },
        {
            "模块": "Agent问答",
            "指标": "指定受访者证据召回率",
            "含义": "要求覆盖的特定受访者是否出现在检索证据中",
            "计算方法": "实际召回的指定受访者数 ÷ 应召回的指定受访者数",
            "V2结果": result(
                agent["expected_participant_recall"],
                agent["participant_hit"],
                agent["participant_total"],
            ),
        },
    ]
