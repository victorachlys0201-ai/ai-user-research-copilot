"""逐字稿说话人解析与证据精确定位。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import EvidenceValidation, RawCandidateRequirement, ValidatedCandidateRequirement


SPEAKER_PATTERN = re.compile(
    r"^(?P<indent>\s*)(?P<label>访谈员|采访者|受访者|用户|Interviewer|Respondent)\s*[:：]\s*",
    re.IGNORECASE,
)

INTERVIEWER_LABELS = {"访谈员", "采访者", "interviewer"}
RESPONDENT_LABELS = {"受访者", "用户", "respondent"}


@dataclass(frozen=True)
class SpeakerSpan:
    role: str
    start_char: int
    end_char: int


def _speaker_role(label: str) -> str:
    normalized = label.casefold()
    if normalized in INTERVIEWER_LABELS:
        return "interviewer"
    if normalized in RESPONDENT_LABELS:
        return "respondent"
    return "unknown"


def parse_speaker_spans(transcript: str) -> list[SpeakerSpan]:
    """返回每个带明确说话人标签的单行发言正文范围。"""

    spans: list[SpeakerSpan] = []
    cursor = 0
    for line in transcript.splitlines(keepends=True):
        line_without_break = line.rstrip("\r\n")
        match = SPEAKER_PATTERN.match(line_without_break)
        if match:
            content_start = cursor + match.end()
            content_end = cursor + len(line_without_break)
            spans.append(
                SpeakerSpan(
                    role=_speaker_role(match.group("label")),
                    start_char=content_start,
                    end_char=content_end,
                )
            )
        cursor += len(line)
    return spans


def _all_occurrences(text: str, quote: str) -> list[int]:
    return [match.start() for match in re.finditer(re.escape(quote), text)]


def validate_quote(transcript: str, quote: str) -> EvidenceValidation:
    """验证引用是否在唯一一段受访者原文中精确出现。"""

    occurrences = _all_occurrences(transcript, quote)
    if not occurrences:
        return EvidenceValidation(
            quote=quote,
            start_char=None,
            end_char=None,
            speaker_role="unknown",
            status="not_found",
            reason="引用无法在逐字稿中精确定位。",
        )
    if len(occurrences) > 1:
        return EvidenceValidation(
            quote=quote,
            start_char=None,
            end_char=None,
            speaker_role="unknown",
            status="ambiguous",
            reason="引用在逐字稿中出现多次，无法唯一定位。",
        )

    start_char = occurrences[0]
    end_char = start_char + len(quote)
    containing_span = next(
        (
            span
            for span in parse_speaker_spans(transcript)
            if span.start_char <= start_char and end_char <= span.end_char
        ),
        None,
    )
    if containing_span is None:
        return EvidenceValidation(
            quote=quote,
            start_char=start_char,
            end_char=end_char,
            speaker_role="unknown",
            status="unknown_speaker",
            reason="引用存在，但无法确认其属于单段受访者发言。",
        )
    if containing_span.role != "respondent":
        return EvidenceValidation(
            quote=quote,
            start_char=start_char,
            end_char=end_char,
            speaker_role="interviewer",
            status="interviewer_quote",
            reason="引用来自访谈员，不能作为用户需求证据。",
        )
    return EvidenceValidation(
        quote=quote,
        start_char=start_char,
        end_char=end_char,
        speaker_role="respondent",
        status="valid",
        reason="引用已在唯一一段受访者原文中精确定位。",
    )


def validate_candidate_requirement(
    transcript: str,
    raw_requirement: RawCandidateRequirement,
    candidate_index: int,
) -> ValidatedCandidateRequirement:
    evidence = [validate_quote(transcript, quote) for quote in raw_requirement.evidence_quotes]
    review_status = "pending" if all(item.status == "valid" for item in evidence) else "blocked"
    return ValidatedCandidateRequirement(
        candidate_id=f"CR-{candidate_index:03d}",
        description=raw_requirement.description,
        expression_type=raw_requirement.expression_type,
        explanation=raw_requirement.explanation,
        evidence=evidence,
        review_status=review_status,
    )

