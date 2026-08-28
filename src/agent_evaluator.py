"""评测Agent路由、工具、统计和证据检索。"""

from __future__ import annotations

from typing import Any

from .models import AgentRunResult


def _actual_requirement_ids(run: AgentRunResult) -> set[str]:
    ids = set(run.plan.requirement_ids)
    for result in run.tool_results:
        ids.update(result.get("requirement_ids", []))
        for item in result.get("items", []):
            if item.get("requirement_id"):
                ids.add(item["requirement_id"])
            ids.update(item.get("requirement_ids", []))
    return ids


def _statistic_matches(expected: dict[str, Any], run: AgentRunResult) -> bool:
    aggregate_results = [
        item
        for item in run.tool_results
        if item.get("tool_name") == "aggregate_requirements"
    ]
    metric = expected["metric"]
    for result in aggregate_results:
        for item in result.get("items", []):
            if metric == "distinct_participants":
                if (
                    item.get("requirement_id") == expected["requirement_id"]
                    and item.get("distinct_participants") == expected["value"]
                    and item.get("coverage_denominator") == expected["denominator"]
                ):
                    return True
            elif metric == "coverage_rate":
                if (
                    item.get("requirement_id") == expected["requirement_id"]
                    and abs(item.get("coverage_rate", -1) - expected["value"]) < 0.001
                    and item.get("coverage_denominator") == expected["denominator"]
                ):
                    return True
            elif metric == "segment_top_distinct_participants":
                if (
                    item.get("segment") == expected["segment"]
                    and set(item.get("requirement_ids", []))
                    == set(expected["requirement_ids"])
                    and item.get("distinct_participants") == expected["value"]
                    and item.get("segment_participant_count")
                    == expected["denominator"]
                ):
                    return True
            elif metric == "distinct_participants_equal":
                if (
                    item.get("value") == expected["value"]
                    and item.get("denominator") == expected["denominator"]
                ):
                    return True
            elif metric == "segment_distinct_participants":
                if (
                    item.get("requirement_id") == expected["requirement_id"]
                    and item.get("segment") == expected["segment"]
                    and item.get("distinct_participants") == expected["value"]
                    and item.get("segment_participant_count")
                    == expected["denominator"]
                ):
                    return True
    return False


def evaluate_agent_runs(
    cases: list[dict[str, Any]], runs: dict[str, AgentRunResult]
) -> dict[str, Any]:
    route_correct = 0
    tool_correct = 0
    requirement_recall_sum = 0.0
    requirement_case_count = 0
    statistic_total = 0
    statistic_correct = 0
    rag_case_total = 0
    rag_hit_count = 0
    participant_total = 0
    participant_hit = 0
    case_results: list[dict[str, Any]] = []

    for case in cases:
        case_id = case["case_id"]
        run = runs.get(case_id)
        if run is None:
            case_results.append({"case_id": case_id, "status": "missing"})
            continue
        actual_tools = [item.tool_name for item in run.plan.tool_calls]
        route_ok = run.plan.route == case["expected_route"]
        tools_ok = actual_tools == case["expected_tools"]
        route_correct += route_ok
        tool_correct += tools_ok

        expected_ids = set(case.get("expected_requirement_ids", []))
        actual_ids = _actual_requirement_ids(run)
        requirement_recall = (
            len(expected_ids & actual_ids) / len(expected_ids) if expected_ids else 1.0
        )
        if expected_ids:
            requirement_recall_sum += requirement_recall
            requirement_case_count += 1

        statistic_checks = [
            _statistic_matches(expected, run)
            for expected in case.get("expected_statistics", [])
        ]
        statistic_total += len(statistic_checks)
        statistic_correct += sum(statistic_checks)

        retrieved_items = [
            item
            for result in run.tool_results
            if result.get("tool_name") == "search_evidence"
            for item in result.get("items", [])
        ]
        rag_hit: bool | None = None
        if "search_evidence" in case["expected_tools"]:
            rag_case_total += 1
            top_three_ids = {
                item["requirement_id"] for item in retrieved_items[:3]
            }
            rag_hit = bool(top_three_ids & expected_ids)
            rag_hit_count += rag_hit

        expected_participants = set(case.get("expected_participant_ids", []))
        actual_participants = {item["participant_id"] for item in retrieved_items}
        if expected_participants:
            participant_total += len(expected_participants)
            participant_hit += len(expected_participants & actual_participants)

        case_results.append(
            {
                "case_id": case_id,
                "question": case["question"],
                "status": "completed",
                "expected_route": case["expected_route"],
                "actual_route": run.plan.route,
                "route_correct": route_ok,
                "expected_tools": case["expected_tools"],
                "actual_tools": actual_tools,
                "tools_correct": tools_ok,
                "expected_requirement_ids": sorted(expected_ids),
                "actual_requirement_ids": sorted(actual_ids),
                "requirement_recall": round(requirement_recall, 4),
                "statistics_correct": statistic_checks,
                "rag_hit_at_3": rag_hit,
            }
        )

    completed_count = sum(item.get("status") == "completed" for item in case_results)

    def ratio(numerator: float, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "evaluation_method": "agent_query_cases_v1",
        "case_count": len(cases),
        "completed_count": completed_count,
        "metrics": {
            "route_accuracy": ratio(route_correct, len(cases)),
            "route_correct": route_correct,
            "tool_selection_accuracy": ratio(tool_correct, len(cases)),
            "tool_correct": tool_correct,
            "mean_requirement_recall": ratio(
                requirement_recall_sum, requirement_case_count
            ),
            "requirement_case_count": requirement_case_count,
            "deterministic_statistic_accuracy": ratio(
                statistic_correct, statistic_total
            ),
            "statistic_correct": statistic_correct,
            "statistic_total": statistic_total,
            "rag_hit_at_3": ratio(rag_hit_count, rag_case_total),
            "rag_hit_count": rag_hit_count,
            "rag_case_total": rag_case_total,
            "expected_participant_recall": ratio(
                participant_hit, participant_total
            ),
            "participant_hit": participant_hit,
            "participant_total": participant_total,
        },
        "case_results": case_results,
        "limitations": [
            "所有指标基于24条预置问题和12份合成访谈，不外推至真实业务环境。",
            "路由由DeepSeek生成，统计和最终数字由确定性程序生成。",
            "RAG Hit@3按每个需检索用例的前三条证据是否包含至少一个预期需求计算。",
        ],
    }


def render_agent_evaluation_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]

    def percent(value: float | None) -> str:
        return "N/A" if value is None else f"{value * 100:.1f}%"

    lines = [
        "# AI用户研究 Copilot：Single-Agent问答评测",
        "",
        "> 本报告基于24条预置问题和12份合成访谈，不代表真实业务效果。",
        "",
        f"- 完成用例：{report['completed_count']}/{report['case_count']}",
        f"- 处理方式选择准确率：{percent(metrics['route_accuracy'])} "
        f"({metrics['route_correct']}/{report['case_count']})",
        f"- 工具选择准确率：{percent(metrics['tool_selection_accuracy'])} "
        f"({metrics['tool_correct']}/{report['case_count']})",
        f"- 平均需求ID召回率：{percent(metrics['mean_requirement_recall'])}",
        f"- 确定性统计准确率：{percent(metrics['deterministic_statistic_accuracy'])} "
        f"({metrics['statistic_correct']}/{metrics['statistic_total']})",
        f"- RAG Hit@3：{percent(metrics['rag_hit_at_3'])} "
        f"({metrics['rag_hit_count']}/{metrics['rag_case_total']})",
        f"- 指定受访者证据召回率：{percent(metrics['expected_participant_recall'])} "
        f"({metrics['participant_hit']}/{metrics['participant_total']})",
        "",
        "## 用例明细",
        "",
        "| 用例 | 路由 | 工具 | 需求召回 | 统计 | RAG@3 |",
        "|---|---|---|---:|---|---|",
    ]
    for item in report["case_results"]:
        if item["status"] != "completed":
            lines.append(f"| {item['case_id']} | 缺失 | 缺失 | — | — | — |")
            continue
        stats = (
            "—"
            if not item["statistics_correct"]
            else ("通过" if all(item["statistics_correct"]) else "失败")
        )
        rag = (
            "—"
            if item["rag_hit_at_3"] is None
            else ("命中" if item["rag_hit_at_3"] else "未命中")
        )
        lines.append(
            f"| {item['case_id']} | {'✓' if item['route_correct'] else '✗'} "
            f"{item['actual_route']} | {'✓' if item['tools_correct'] else '✗'} | "
            f"{item['requirement_recall'] * 100:.0f}% | {stats} | {rag} |"
        )
    lines.extend(
        ["", "## 局限", "", *[f"- {item}" for item in report["limitations"]], ""]
    )
    return "\n".join(lines)
