"""批量运行24条Single-Agent用例并生成评测报告。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from .agent_evaluator import evaluate_agent_runs, render_agent_evaluation_markdown
from .agent_router import AgentRoutingError, DeepSeekAgentRouter, ROUTER_PROMPT_VERSION
from .config import ConfigurationError, DeepSeekSettings
from .models import AgentRunResult
from .research_agent import ResearchAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行并评测Single-Agent问题集。")
    parser.add_argument("--cases", type=Path, default=Path("eval/query_cases.json"))
    parser.add_argument(
        "--library", type=Path, default=Path("outputs/requirement_library.json")
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/agent_runs"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    parser.add_argument(
        "--json-output", type=Path, default=Path("outputs/agent_evaluation.json")
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("outputs/agent_evaluation.md"),
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    if args.limit is not None and args.limit <= 0:
        print("Agent评测失败：--limit必须大于0。", file=sys.stderr)
        return 1
    try:
        cases_payload = json.loads(args.cases.read_text(encoding="utf-8"))
        cases = cases_payload["cases"]
        library = json.loads(args.library.read_text(encoding="utf-8"))
        settings = DeepSeekSettings.from_environment()
        agent = ResearchAgent(
            router=DeepSeekAgentRouter(settings), requirement_library=library
        )
    except (ConfigurationError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Agent评测失败：{exc}", file=sys.stderr)
        return 1

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    completed_new = 0
    failures: list[dict[str, str]] = []
    for case in cases:
        run_path = args.runs_dir / f"{case['case_id']}.json"
        if run_path.exists() and not args.overwrite:
            continue
        if args.limit is not None and completed_new >= args.limit:
            break
        print(f"正在运行 {case['case_id']}：{case['question']}")
        try:
            result = agent.run(case["question"])
            run_path.write_text(
                result.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            completed_new += 1
            print(
                f"完成 {case['case_id']}：{result.plan.route} / "
                f"{[item.tool_name for item in result.plan.tool_calls]}"
            )
        except (AgentRoutingError, OSError, ValueError, ValidationError) as exc:
            failures.append({"case_id": case["case_id"], "error": str(exc)})
            print(f"失败 {case['case_id']}：{exc}", file=sys.stderr)
        if args.delay_seconds and completed_new:
            time.sleep(args.delay_seconds)

    runs: dict[str, AgentRunResult] = {}
    for path in sorted(args.runs_dir.glob("Q*.json")):
        try:
            runs[path.stem] = AgentRunResult.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError):
            continue
    report = evaluate_agent_runs(cases, runs)
    report["test_set_version"] = cases_payload.get("version")
    report["model"] = settings.model
    report["router_prompt_version"] = ROUTER_PROMPT_VERSION
    report["run_failures"] = failures
    args.json_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.markdown_output.write_text(
        render_agent_evaluation_markdown(report), encoding="utf-8"
    )
    print(
        f"评测报告已生成：完成{report['completed_count']}/{report['case_count']}，"
        f"本次失败{len(failures)}。"
    )
    print(f"报告：{args.markdown_output.resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
