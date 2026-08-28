"""访谈文本读取与结果保存。"""

from __future__ import annotations

import json
from pathlib import Path

from .models import InterviewAnalysisResult


TRANSCRIPT_HEADING = "## 逐字稿"


def read_transcript(path: Path) -> str:
    raw_text = path.read_text(encoding="utf-8")
    if TRANSCRIPT_HEADING in raw_text:
        _, body = raw_text.split(TRANSCRIPT_HEADING, maxsplit=1)
        transcript = body.strip()
    else:
        transcript = raw_text.strip()
    if not transcript:
        raise ValueError("文件中没有可分析的逐字稿。")
    return transcript


def write_analysis_result(path: Path, result: InterviewAnalysisResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.model_dump(mode="json")
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

