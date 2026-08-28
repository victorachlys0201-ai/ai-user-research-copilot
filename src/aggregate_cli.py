"""生成标准需求库和确定性统计。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .models import InterviewAnalysisResult, InterviewMappingResult
from .requirement_library import (
    build_requirement_library,
    render_requirement_library_markdown,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="聚合标准需求库。")
    parser.add_argument("--analyses-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--mappings-dir", type=Path, default=Path("outputs/mappings")
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=Path("data/standard_requirements.json"),
    )
    parser.add_argument(
        "--json-output", type=Path, default=Path("outputs/requirement_library.json")
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("outputs/requirement_library.md"),
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    try:
        analyses = [
            InterviewAnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(args.analyses_dir.glob("INT-*.analysis.json"))
        ]
        mappings = [
            InterviewMappingResult.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(args.mappings_dir.glob("INT-*.mapping.json"))
        ]
        if not analyses:
            raise ValueError("没有可聚合的访谈分析结果。")
        standard_requirements = json.loads(
            args.requirements.read_text(encoding="utf-8")
        )
        library = build_requirement_library(
            analyses, mappings, standard_requirements
        )
        args.json_output.write_text(
            json.dumps(library, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        args.markdown_output.write_text(
            render_requirement_library_markdown(library), encoding="utf-8"
        )
    except (OSError, ValueError, json.JSONDecodeError, ValidationError) as exc:
        print(f"需求库生成失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"需求库生成完成：归并{library['assigned_mention_count']}条，"
        f"待归类{library['unmatched_count']}条。"
    )
    print(f"需求库：{args.markdown_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
