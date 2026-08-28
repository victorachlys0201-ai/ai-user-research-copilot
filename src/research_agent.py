"""执行Single-Agent只读计划，并用确定性结果组装可追溯回答。"""

from __future__ import annotations

from typing import Any

from .agent_router import DeepSeekAgentRouter, ROUTER_PROMPT_VERSION
from .models import AgentRunMetadata, AgentRunResult, AgentToolCall
from .research_tools import ResearchTools


def _collect_requirement_ids(tool_result: dict[str, Any]) -> list[str]:
    collected: list[str] = []
    for item in tool_result.get("items", []):
        if item.get("requirement_id"):
            collected.append(item["requirement_id"])
        collected.extend(item.get("requirement_ids", []))
    return list(dict.fromkeys(collected))


def _recommended_evidence_limit(tool_result: dict[str, Any]) -> int:
    """根据确定性统计结果决定证据下限，避免模型top_k少于已知用户数。"""

    operation = tool_result.get("operation")
    items = tool_result.get("items", [])
    if operation == "requirement_counts":
        return sum(item.get("distinct_participants", 0) for item in items)
    if operation == "segment_distribution":
        return sum(item.get("distinct_participants", 0) for item in items)
    if operation == "segment_top":
        return sum(
            item.get("distinct_participants", 0)
            * max(1, len(item.get("requirement_ids", [])))
            for item in items
        )
    return 0


def _format_requirement(requirement_id: str, tools: ResearchTools) -> str:
    requirement = tools.requirements[requirement_id]
    return f"{requirement_id}「{requirement['name']}」"


def compose_answer(
    *,
    question: str,
    route: str,
    requirement_ids: list[str],
    tool_results: list[dict[str, Any]],
    tools: ResearchTools,
) -> str:
    """不用模型生成数字或引用，所有内容直接来自需求库和工具结果。"""

    if route == "refuse":
        return "当前研究数据不足以回答该问题，研究问答也不执行修改、删除或外部写入操作。"
    if route == "direct":
        if requirement_ids:
            definitions = [
                f"{_format_requirement(requirement_id, tools)}："
                f"{tools.requirements[requirement_id]['definition']}"
                for requirement_id in requirement_ids
            ]
            return "\n".join(definitions)
        if "待归类" in question:
            return (
                "待归类是指候选需求无法可靠归入现有标准需求的状态。"
                "它不会被强制合并，也不进入标准需求排名，需由用户进一步审核。"
            )
        if "独立用户数" in question and "提及数" in question:
            return (
                "独立用户数统计至少一次提及某需求的不同受访者人数；"
                "需求提及数统计审核通过并归并到该需求的有效候选数量。"
                "同一受访者可以贡献多次提及，但独立用户数只计一人。"
            )
        return "该问题可直接根据当前研究项目的标准定义回答。"

    sections: list[str] = []
    aggregate_results = [
        item for item in tool_results if item["tool_name"] == "aggregate_requirements"
    ]
    for result in aggregate_results:
        operation = result["operation"]
        if operation == "requirement_counts":
            for item in result["items"]:
                if "所有" in question:
                    if item["distinct_participants"] < item["coverage_denominator"]:
                        sections.append(
                            "不支持。仅"
                            f"{item['distinct_participants']}名独立受访者提及"
                            f"{_format_requirement(item['requirement_id'], tools)}，"
                            f"占{item['coverage_denominator']}名受访者的"
                            f"{item['coverage_rate'] * 100:.1f}%。"
                        )
                    else:
                        sections.append("支持。当前范围内所有受访者均提及该需求。")
                else:
                    sections.append(
                        f"{_format_requirement(item['requirement_id'], tools)}："
                        f"{item['distinct_participants']}/{item['coverage_denominator']}名，"
                        f"覆盖率{item['coverage_rate'] * 100:.1f}%，"
                        f"共{item['mention_count']}次有效提及。"
                    )
        elif operation == "segment_top":
            for item in result["items"]:
                names = "、".join(
                    _format_requirement(requirement_id, tools)
                    for requirement_id in item["requirement_ids"]
                )
                sections.append(
                    f"{item['segment']}群体中并列最高的是{names}，"
                    f"均为{item['distinct_participants']}/"
                    f"{item['segment_participant_count']}名。"
                )
        elif operation == "distinct_equal":
            item = result["items"][0]
            names = "、".join(
                _format_requirement(requirement_id, tools)
                for requirement_id in item["requirement_ids"]
            )
            sections.append(f"被{item['value']}名独立用户提到的需求有：{names}。")
        elif operation == "segment_distribution":
            nonzero_items = [item for item in result["items"] if item["distinct_participants"]]
            distributions = "；".join(
                f"{item['segment']}{item['distinct_participants']}/"
                f"{item['segment_participant_count']}名"
                for item in nonzero_items
            )
            if nonzero_items:
                sections.append(
                    f"{_format_requirement(nonzero_items[0]['requirement_id'], tools)}"
                    f"的分群分布为：{distributions}。"
                )

    search_results = [
        item for item in tool_results if item["tool_name"] == "search_evidence"
    ]
    for result in search_results:
        if not result["items"]:
            sections.append("当前访谈中没有检索到足够相关的证据。")
            continue
        sections.append(f"检索到{len(result['items'])}条独立受访者证据：")
        sections.extend(
            f"- {item['participant_id']}（{item['segment']}，{item['interview_id']}，"
            f"{_format_requirement(item['requirement_id'], tools)}）：“{item['quote']}”"
            for item in result["items"]
        )
    return "\n".join(sections)


class ResearchAgent:
    def __init__(
        self,
        *,
        router: DeepSeekAgentRouter,
        requirement_library: dict[str, Any],
    ) -> None:
        self.router = router
        self.requirement_library = requirement_library
        self.tools = ResearchTools(requirement_library)

    def run(self, question: str) -> AgentRunResult:
        plan, attempt_count, elapsed_ms = self.router.create_plan(
            question=question, requirement_library=self.requirement_library
        )
        tool_results: list[dict[str, Any]] = []
        resolved_requirement_ids = list(plan.requirement_ids)
        evidence_limit_hint = 0

        for call in plan.tool_calls:
            resolved_call = call
            if (
                call.tool_name == "search_evidence"
                and not call.requirement_ids
                and resolved_requirement_ids
            ):
                resolved_call = call.model_copy(
                    update={"requirement_ids": resolved_requirement_ids}
                )
            if call.tool_name == "search_evidence" and evidence_limit_hint:
                resolved_call = resolved_call.model_copy(
                    update={"top_k": min(12, max(call.top_k, evidence_limit_hint))}
                )
            if call.tool_name == "aggregate_requirements":
                result = self.tools.aggregate_requirements(resolved_call)
                aggregate_ids = _collect_requirement_ids(result)
                if aggregate_ids:
                    resolved_requirement_ids = aggregate_ids
                evidence_limit_hint = max(
                    evidence_limit_hint, _recommended_evidence_limit(result)
                )
            else:
                result = self.tools.search_evidence(resolved_call)
                search_ids = _collect_requirement_ids(result)
                if search_ids:
                    resolved_requirement_ids = list(
                        dict.fromkeys(resolved_requirement_ids + search_ids)
                    )
            tool_results.append(result)

        answer = compose_answer(
            question=question,
            route=plan.route,
            requirement_ids=resolved_requirement_ids,
            tool_results=tool_results,
            tools=self.tools,
        )
        return AgentRunResult(
            question=question,
            plan=plan,
            tool_results=tool_results,
            answer=answer,
            data_scope={
                "interviews": self.requirement_library["interview_count"],
                "participants": self.requirement_library["participant_count"],
                "segments": self.requirement_library["segment_participant_counts"],
                "data_origin": self.requirement_library["data_origin"],
            },
            limitations=[
                "结果基于12份合成访谈，不代表真实用户总体。",
                "当前需求库使用synthetic_demo_auto_accept策略验证后端闭环。",
                f"当前有{self.requirement_library['unmatched_count']}条候选处于待归类。",
            ],
            metadata=AgentRunMetadata(
                model=self.router.settings.model,
                router_prompt_version=ROUTER_PROMPT_VERSION,
                elapsed_ms=elapsed_ms,
                attempt_count=attempt_count,
            ),
        )
