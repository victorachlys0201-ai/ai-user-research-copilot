"""结构化提取、证据校验和分析结果模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ExpressionType = Literal["explicit", "implicit", "mixed"]
EvidenceStatus = Literal[
    "valid",
    "not_found",
    "ambiguous",
    "interviewer_quote",
    "unknown_speaker",
]
ReviewStatus = Literal["pending", "blocked"]
MappingStatus = Literal["assigned", "unmatched"]
AgentRoute = Literal["direct", "search", "aggregate", "combined", "refuse"]
AgentToolName = Literal["search_evidence", "aggregate_requirements"]
AggregateOperation = Literal[
    "requirement_counts",
    "segment_top",
    "distinct_equal",
    "segment_distribution",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RawCandidateRequirement(StrictModel):
    """模型直接返回、尚未执行证据校验的候选需求。"""

    description: str = Field(min_length=2, max_length=200)
    expression_type: ExpressionType
    evidence_quotes: list[str] = Field(min_length=1, max_length=3)
    explanation: str = Field(min_length=2, max_length=300)

    @model_validator(mode="after")
    def validate_quotes(self) -> "RawCandidateRequirement":
        if any(not quote.strip() for quote in self.evidence_quotes):
            raise ValueError("evidence_quotes不能包含空文本。")
        if len(set(self.evidence_quotes)) != len(self.evidence_quotes):
            raise ValueError("同一候选需求中不能重复引用相同证据。")
        return self


class RawInterviewExtraction(StrictModel):
    """模型JSON Output的顶层结构。"""

    candidate_requirements: list[RawCandidateRequirement] = Field(max_length=12)


class EvidenceValidation(StrictModel):
    quote: str
    start_char: int | None
    end_char: int | None
    speaker_role: Literal["respondent", "interviewer", "unknown"]
    status: EvidenceStatus
    reason: str

    @model_validator(mode="after")
    def validate_offsets(self) -> "EvidenceValidation":
        if self.status == "valid":
            if self.start_char is None or self.end_char is None:
                raise ValueError("有效证据必须包含字符位置。")
            if self.end_char <= self.start_char:
                raise ValueError("证据结束位置必须大于开始位置。")
        return self


class ValidatedCandidateRequirement(StrictModel):
    candidate_id: str
    description: str
    expression_type: ExpressionType
    explanation: str
    evidence: list[EvidenceValidation] = Field(min_length=1)
    review_status: ReviewStatus


class RunMetadata(StrictModel):
    provider: Literal["deepseek"] = "deepseek"
    model: str
    prompt_version: str
    elapsed_ms: int = Field(ge=0)
    attempt_count: int = Field(ge=1)


class InterviewAnalysisResult(StrictModel):
    interview_id: str
    participant_id: str
    segment: str
    candidate_requirements: list[ValidatedCandidateRequirement]
    blocked_requirement_count: int = Field(ge=0)
    metadata: RunMetadata


class RawMappingDecision(StrictModel):
    """模型返回的单条归并判断。"""

    candidate_id: str = Field(min_length=1)
    status: MappingStatus
    requirement_id: str | None = None
    reason: str = Field(min_length=2, max_length=300)
    alternative_requirement_ids: list[str] = Field(default_factory=list, max_length=2)

    @model_validator(mode="after")
    def validate_mapping_status(self) -> "RawMappingDecision":
        if self.status == "assigned" and not self.requirement_id:
            raise ValueError("assigned状态必须提供requirement_id。")
        if self.status == "unmatched" and self.requirement_id is not None:
            raise ValueError("unmatched状态不得提供requirement_id。")
        if len(set(self.alternative_requirement_ids)) != len(
            self.alternative_requirement_ids
        ):
            raise ValueError("alternative_requirement_ids不得重复。")
        if self.requirement_id in self.alternative_requirement_ids:
            raise ValueError("已归并需求不得同时出现在备选需求中。")
        return self


class RawInterviewMapping(StrictModel):
    """模型返回的一份访谈归并结果。"""

    mappings: list[RawMappingDecision] = Field(max_length=12)


class InterviewMappingResult(StrictModel):
    """通过候选ID与标准需求ID校验后的归并结果。"""

    interview_id: str
    participant_id: str
    segment: str
    source_prompt_version: str
    mappings: list[RawMappingDecision]
    excluded_candidate_ids: list[str]
    metadata: RunMetadata

    @model_validator(mode="after")
    def validate_candidate_ids(self) -> "InterviewMappingResult":
        mapped_ids = [item.candidate_id for item in self.mappings]
        if len(set(mapped_ids)) != len(mapped_ids):
            raise ValueError("归并结果中candidate_id不得重复。")
        if len(set(self.excluded_candidate_ids)) != len(self.excluded_candidate_ids):
            raise ValueError("excluded_candidate_ids不得重复。")
        if set(mapped_ids) & set(self.excluded_candidate_ids):
            raise ValueError("候选不能同时处于归并和排除列表。")
        return self


class AgentToolCall(StrictModel):
    """Single-Agent可选择的只读工具调用。"""

    tool_name: AgentToolName
    operation: AggregateOperation | None = None
    requirement_ids: list[str] = Field(default_factory=list, max_length=12)
    segments: list[str] = Field(default_factory=list, max_length=4)
    value: int | None = Field(default=None, ge=0)
    query: str | None = Field(default=None, max_length=300)
    top_k: int = Field(default=3, ge=1, le=12)

    @model_validator(mode="after")
    def validate_tool_arguments(self) -> "AgentToolCall":
        if len(set(self.requirement_ids)) != len(self.requirement_ids):
            raise ValueError("工具参数中的requirement_ids不得重复。")
        if len(set(self.segments)) != len(self.segments):
            raise ValueError("工具参数中的segments不得重复。")
        if self.tool_name == "search_evidence":
            if not self.query or not self.query.strip():
                raise ValueError("search_evidence必须提供query。")
            if self.operation is not None or self.value is not None:
                raise ValueError("search_evidence不得提供统计参数。")
        else:
            if self.operation is None:
                raise ValueError("aggregate_requirements必须提供operation。")
            if self.query is not None:
                raise ValueError("aggregate_requirements不得提供query。")
            if self.operation == "requirement_counts" and not self.requirement_ids:
                raise ValueError("requirement_counts必须提供requirement_ids。")
            if self.operation == "segment_top" and not self.segments:
                raise ValueError("segment_top必须提供segments。")
            if self.operation == "distinct_equal" and self.value is None:
                raise ValueError("distinct_equal必须提供value。")
            if self.operation == "segment_distribution" and len(
                self.requirement_ids
            ) != 1:
                raise ValueError("segment_distribution必须提供一个requirement_id。")
        return self


class AgentPlan(StrictModel):
    """模型生成、尚待本地ID校验的只读处理计划。"""

    route: AgentRoute
    requirement_ids: list[str] = Field(default_factory=list, max_length=12)
    tool_calls: list[AgentToolCall] = Field(default_factory=list, max_length=2)
    reasoning_summary: str = Field(min_length=2, max_length=300)

    @model_validator(mode="after")
    def validate_route_tools(self) -> "AgentPlan":
        expected_tools = {
            "direct": [],
            "search": ["search_evidence"],
            "aggregate": ["aggregate_requirements"],
            "combined": ["aggregate_requirements", "search_evidence"],
            "refuse": [],
        }[self.route]
        actual_tools = [item.tool_name for item in self.tool_calls]
        if actual_tools != expected_tools:
            raise ValueError(
                f"{self.route}路由的工具顺序必须是{expected_tools}。"
            )
        if len(set(self.requirement_ids)) != len(self.requirement_ids):
            raise ValueError("计划中的requirement_ids不得重复。")
        return self


class AgentRunMetadata(StrictModel):
    provider: Literal["deepseek"] = "deepseek"
    model: str
    router_prompt_version: str
    elapsed_ms: int = Field(ge=0)
    attempt_count: int = Field(ge=1)


class AgentRunResult(StrictModel):
    question: str
    plan: AgentPlan
    tool_results: list[dict]
    answer: str
    data_scope: dict
    limitations: list[str]
    metadata: AgentRunMetadata
