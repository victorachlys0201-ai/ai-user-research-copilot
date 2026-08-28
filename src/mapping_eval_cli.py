"""需求归并离线评测入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .mapping_evaluator import (
    evaluate_mappings,
    render_mapping_evaluation_markdown,
)
from .models import InterviewAnalysisResult, InterviewMappingResult


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评测标准需求归并结果。")
    parser.add_argument("--analyses-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--mappings-dir", type=Path, default=Path("outputs/mappings")
    )
    parser.add_argument("--gold", type=Path, default=Path("eval/gold_truth.json"))
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("outputs/mapping_evaluation.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("outputs/mapping_evaluation.md"),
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
        gold_truth = json.loads(args.gold.read_text(encoding="utf-8"))
        if not analyses or not mappings:
            raise ValueError("分析结果或归并结果为空。")
        report = evaluate_mappings(analyses, mappings, gold_truth)
        args.json_output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        args.markdown_output.write_text(
            render_mapping_evaluation_markdown(report), encoding="utf-8"
        )
    except (OSError, ValueError, json.JSONDecodeError, ValidationError) as exc:
        print(f"归并评测失败：{exc}", file=sys.stderr)
        return 1

    metrics = report["metrics"]
    print(
        f"归并评测完成：正确{metrics['correct_candidate_mappings']}/"
        f"{metrics['evaluable_candidates']}，待归类{metrics['unmatched_total']}条。"
    )
    print(f"报告：{args.markdown_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
