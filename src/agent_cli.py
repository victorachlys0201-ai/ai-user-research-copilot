"""运行一次Single-Agent研究问答。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .agent_router import AgentRoutingError, DeepSeekAgentRouter
from .config import ConfigurationError, DeepSeekSettings
from .research_agent import ResearchAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行受约束研究问答。")
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--library", type=Path, default=Path("outputs/requirement_library.json")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/agent_answer.json"))
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    try:
        library = json.loads(args.library.read_text(encoding="utf-8"))
        settings = DeepSeekSettings.from_environment()
        agent = ResearchAgent(
            router=DeepSeekAgentRouter(settings), requirement_library=library
        )
        result = agent.run(args.question)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except (
        ConfigurationError,
        AgentRoutingError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        ValidationError,
    ) as exc:
        print(f"研究问答失败：{exc}", file=sys.stderr)
        return 1

    print(result.answer)
    print(f"\n处理方式：{result.plan.route}")
    print(f"工具：{[item.tool_name for item in result.plan.tool_calls]}")
    print(f"结果：{args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
