"""Single-Agent可调用的只读证据检索和确定性统计工具。"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .models import AgentToolCall


def _text_tokens(text: str) -> list[str]:
    lowered = text.casefold()
    ascii_words = re.findall(r"[a-z0-9]+", lowered)
    cjk_chars = re.findall(r"[\u3400-\u9fff]", lowered)
    cjk_bigrams = [
        cjk_chars[index] + cjk_chars[index + 1]
        for index in range(len(cjk_chars) - 1)
    ]
    return ascii_words + cjk_chars + cjk_bigrams


class ResearchTools:
    """只读取需求库，不包含任何修改、删除或外部写入能力。"""

    def __init__(self, requirement_library: dict[str, Any]) -> None:
        self.library = requirement_library
        self.requirements = {
            item["requirement_id"]: item
            for item in requirement_library.get("requirements", [])
        }
        if not self.requirements:
            raise ValueError("需求库为空。")

    @property
    def requirement_ids(self) -> set[str]:
        return set(self.requirements)

    @property
    def segments(self) -> set[str]:
        return set(self.library.get("segment_participant_counts", {}))

    def rank_requirement_ids(self, query: str, *, top_k: int = 3) -> list[str]:
        """用本地TF-IDF字符特征召回标准需求，不调用模型或外部服务。"""

        documents: dict[str, Counter[str]] = {}
        for requirement_id, item in self.requirements.items():
            core_text = " ".join(
                [item["name"], item["definition"], item["theme"]]
            )
            mention_text = " ".join(
                mention["candidate_description"]
                + " "
                + " ".join(evidence["quote"] for evidence in mention["evidence"])
                for mention in item.get("mentions", [])
            )
            tokens = _text_tokens((core_text + " ") * 3 + mention_text)
            documents[requirement_id] = Counter(tokens)

        document_frequency = Counter(
            token for counts in documents.values() for token in counts
        )
        document_count = len(documents)
        query_counts = Counter(_text_tokens(query))

        def tfidf_vector(counts: Counter[str]) -> dict[str, float]:
            return {
                token: count
                * (math.log((document_count + 1) / (document_frequency[token] + 1)) + 1)
                for token, count in counts.items()
            }

        query_vector = tfidf_vector(query_counts)
        query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
        scores: list[tuple[float, str]] = []
        for requirement_id, counts in documents.items():
            document_vector = tfidf_vector(counts)
            document_norm = math.sqrt(
                sum(value * value for value in document_vector.values())
            )
            dot_product = sum(
                query_vector.get(token, 0.0) * value
                for token, value in document_vector.items()
            )
            score = (
                dot_product / (query_norm * document_norm)
                if query_norm and document_norm
                else 0.0
            )
            scores.append((score, requirement_id))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [requirement_id for _, requirement_id in scores[:top_k]]

    def search_evidence(self, call: AgentToolCall) -> dict[str, Any]:
        if call.tool_name != "search_evidence":
            raise ValueError("工具调用类型不是search_evidence。")
        requirement_ids = call.requirement_ids or self.rank_requirement_ids(
            call.query or "", top_k=3
        )
        invalid = set(requirement_ids) - self.requirement_ids
        if invalid:
            raise ValueError(f"不存在的标准需求ID：{sorted(invalid)}。")
        invalid_segments = set(call.segments) - self.segments
        if invalid_segments:
            raise ValueError(f"不存在的用户分群：{sorted(invalid_segments)}。")

        query_tokens = set(_text_tokens(call.query or ""))
        candidates: list[tuple[float, dict[str, Any]]] = []
        requirement_order = {
            requirement_id: index
            for index, requirement_id in enumerate(requirement_ids)
        }
        for requirement_id in requirement_ids:
            requirement = self.requirements[requirement_id]
            for mention in requirement.get("mentions", []):
                if call.segments and mention["segment"] not in call.segments:
                    continue
                for evidence in mention["evidence"]:
                    evidence_tokens = set(
                        _text_tokens(
                            mention["candidate_description"] + " " + evidence["quote"]
                        )
                    )
                    overlap = len(query_tokens & evidence_tokens)
                    score = overlap - requirement_order[requirement_id] * 0.01
                    candidates.append(
                        (
                            score,
                            {
                                "requirement_id": requirement_id,
                                "requirement_name": requirement["name"],
                                "interview_id": mention["interview_id"],
                                "participant_id": mention["participant_id"],
                                "segment": mention["segment"],
                                "candidate_id": mention["candidate_id"],
                                "quote": evidence["quote"],
                                "start_char": evidence["start_char"],
                                "end_char": evidence["end_char"],
                                "retrieval_score": round(score, 4),
                            },
                        )
                    )
        candidates.sort(
            key=lambda item: (
                -item[0],
                item[1]["requirement_id"],
                item[1]["participant_id"],
                item[1]["start_char"] or -1,
            )
        )

        selected: list[dict[str, Any]] = []
        seen_participants: set[tuple[str, str]] = set()
        for _, item in candidates:
            participant_key = (item["requirement_id"], item["participant_id"])
            if participant_key in seen_participants:
                continue
            selected.append(item)
            seen_participants.add(participant_key)
            if len(selected) >= call.top_k:
                break
        return {
            "tool_name": "search_evidence",
            "query": call.query,
            "requirement_ids": requirement_ids,
            "segments": call.segments,
            "top_k": call.top_k,
            "items": selected,
        }

    def aggregate_requirements(self, call: AgentToolCall) -> dict[str, Any]:
        if call.tool_name != "aggregate_requirements" or call.operation is None:
            raise ValueError("工具调用类型不是aggregate_requirements。")
        invalid = set(call.requirement_ids) - self.requirement_ids
        if invalid:
            raise ValueError(f"不存在的标准需求ID：{sorted(invalid)}。")
        invalid_segments = set(call.segments) - self.segments
        if invalid_segments:
            raise ValueError(f"不存在的用户分群：{sorted(invalid_segments)}。")

        items: list[dict[str, Any]] = []
        if call.operation == "requirement_counts":
            for requirement_id in call.requirement_ids:
                requirement = self.requirements[requirement_id]
                items.append(
                    {
                        "requirement_id": requirement_id,
                        "requirement_name": requirement["name"],
                        "distinct_participants": requirement[
                            "unique_participant_count"
                        ],
                        "mention_count": requirement["mention_count"],
                        "coverage_numerator": requirement["coverage"]["numerator"],
                        "coverage_denominator": requirement["coverage"]["denominator"],
                        "coverage_rate": requirement["coverage"]["rate"],
                    }
                )
        elif call.operation == "segment_top":
            for segment in call.segments:
                counts = {
                    requirement_id: item.get("segment_distribution", {}).get(
                        segment, 0
                    )
                    for requirement_id, item in self.requirements.items()
                }
                max_count = max(counts.values(), default=0)
                top_ids = sorted(
                    requirement_id
                    for requirement_id, count in counts.items()
                    if count == max_count and count > 0
                )
                items.append(
                    {
                        "segment": segment,
                        "requirement_ids": top_ids,
                        "requirements": [
                            {
                                "requirement_id": requirement_id,
                                "requirement_name": self.requirements[requirement_id][
                                    "name"
                                ],
                            }
                            for requirement_id in top_ids
                        ],
                        "distinct_participants": max_count,
                        "segment_participant_count": self.library[
                            "segment_participant_counts"
                        ][segment],
                    }
                )
        elif call.operation == "distinct_equal":
            requirement_ids = sorted(
                requirement_id
                for requirement_id, item in self.requirements.items()
                if item["unique_participant_count"] == call.value
            )
            items.append(
                {
                    "value": call.value,
                    "requirement_ids": requirement_ids,
                    "requirements": [
                        {
                            "requirement_id": requirement_id,
                            "requirement_name": self.requirements[requirement_id][
                                "name"
                            ],
                        }
                        for requirement_id in requirement_ids
                    ],
                    "denominator": self.library["participant_count"],
                }
            )
        elif call.operation == "segment_distribution":
            requirement_id = call.requirement_ids[0]
            requirement = self.requirements[requirement_id]
            for segment, denominator in self.library[
                "segment_participant_counts"
            ].items():
                count = requirement.get("segment_distribution", {}).get(segment, 0)
                items.append(
                    {
                        "requirement_id": requirement_id,
                        "requirement_name": requirement["name"],
                        "segment": segment,
                        "distinct_participants": count,
                        "segment_participant_count": denominator,
                        "coverage_rate": round(count / denominator, 4)
                        if denominator
                        else 0.0,
                    }
                )
        return {
            "tool_name": "aggregate_requirements",
            "operation": call.operation,
            "items": items,
            "calculation_scope": {
                "interviews": self.library["interview_count"],
                "participants": self.library["participant_count"],
                "review_policy": self.library["review_policy"],
            },
        }
