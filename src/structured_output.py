"""结构化模型输出的通用解析和脱敏诊断。"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError


class StructuredOutputError(RuntimeError):
    """结构化输出为空、截断或顶层类型错误。"""


def parse_json_content(content: str) -> dict[str, Any]:
    """解析JSON，并兼容少数兼容服务错误添加的Markdown代码块。"""

    stripped = content.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        first_newline = stripped.find("\n")
        if first_newline != -1:
            stripped = stripped[first_newline + 1 : -3].strip()
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise StructuredOutputError("模型返回的JSON顶层不是对象。")
    return parsed


def describe_structure_error(
    exc: Exception,
    *,
    finish_reason: str | None = None,
    content_length: int | None = None,
) -> str:
    """生成不包含模型原文、逐字稿或密钥的诊断信息。"""

    context = []
    if finish_reason:
        context.append(f"finish_reason={finish_reason}")
    if content_length is not None:
        context.append(f"content_chars={content_length}")
    suffix = f"（{', '.join(context)}）" if context else ""

    if isinstance(exc, ValidationError):
        issues = []
        for item in exc.errors(include_url=False)[:3]:
            location = ".".join(str(part) for part in item["loc"])
            issues.append(f"{location}: {item['msg']}")
        return f"Schema校验失败：{'；'.join(issues)}{suffix}"
    if isinstance(exc, json.JSONDecodeError):
        return f"JSON解析失败：第{exc.lineno}行第{exc.colno}列{suffix}"
    return f"{exc}{suffix}"
