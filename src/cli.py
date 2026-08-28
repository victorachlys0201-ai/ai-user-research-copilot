"""单份访谈分析命令行入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigurationError, DeepSeekSettings
from .extractor import DeepSeekExtractor, ExtractionError
from .io_utils import read_transcript, write_analysis_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="使用DeepSeek分析单份访谈逐字稿。")
    parser.add_argument("--input", required=True, type=Path, help="逐字稿文件路径")
    parser.add_argument("--participant-id", required=True, help="受访者匿名编号")
    parser.add_argument("--segment", required=True, help="受访者分群")
    parser.add_argument("--interview-id", help="访谈编号；默认使用输入文件名")
    parser.add_argument("--output", type=Path, help="结果JSON路径")
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args()
    interview_id = args.interview_id or args.input.stem
    output_path = args.output or Path("outputs") / f"{interview_id}.analysis.json"

    try:
        transcript = read_transcript(args.input)
        settings = DeepSeekSettings.from_environment()
        extractor = DeepSeekExtractor(settings)
        result = extractor.analyze(
            interview_id=interview_id,
            participant_id=args.participant_id,
            segment=args.segment,
            transcript=transcript,
        )
        write_analysis_result(output_path, result)
    except (ConfigurationError, ExtractionError, OSError, ValueError) as exc:
        print(f"分析失败：{exc}", file=sys.stderr)
        return 1

    print(f"分析完成：{output_path.resolve()}")
    print(
        f"候选需求 {len(result.candidate_requirements)} 条，"
        f"证据异常阻断 {result.blocked_requirement_count} 条。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

