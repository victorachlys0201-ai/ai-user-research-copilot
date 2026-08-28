"""离线评测命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .evaluator import evaluate_results, render_markdown
from .models import InterviewAnalysisResult


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评测已有访谈分析结果。")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--gold", type=Path, default=Path("eval/gold_truth.json"))
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("outputs/evaluation_report.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("outputs/evaluation_report.md"),
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()

    try:
        gold_truth = json.loads(args.gold.read_text(encoding="utf-8"))
        results = [
            InterviewAnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(args.outputs_dir.glob("INT-*.analysis.json"))
        ]
        if not results:
            raise ValueError("未找到INT-*.analysis.json结果文件。")
        report = evaluate_results(results, gold_truth)
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError, ValidationError) as exc:
        print(f"评测失败：{exc}", file=sys.stderr)
        return 1

    metrics = report["metrics"]
    print(
        f"评测完成：{report['processed_interviews']}份访谈；"
        f"精确真值证据命中{metrics['exact_gold_evidence_matches']}/"
        f"{metrics['total_gold_requirements']}；"
        f"有效证据{metrics['valid_evidence_count']}/"
        f"{metrics['total_evidence_count']}。"
    )
    print(f"报告：{args.markdown_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
