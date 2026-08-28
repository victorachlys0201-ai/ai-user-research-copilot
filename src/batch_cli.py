"""顺序批量分析访谈，支持跳过已有结果后继续运行。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import ConfigurationError, DeepSeekSettings
from .extractor import DeepSeekExtractor, ExtractionError
from .io_utils import read_transcript, write_analysis_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="顺序批量分析合成访谈。")
    parser.add_argument(
        "--scenario-cards",
        type=Path,
        default=Path("data/scenario_cards.json"),
        help="场景卡JSON路径",
    )
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=Path("data/transcripts"),
        help="逐字稿目录",
    )
    parser.add_argument(
        "--outputs-dir", type=Path, default=Path("outputs"), help="结果目录"
    )
    parser.add_argument("--limit", type=int, help="本次最多新分析的访谈数")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有分析结果")
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.5,
        help="两次真实请求之间的等待秒数",
    )
    return parser


def load_scenario_cards(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cards = payload.get("scenario_cards")
    if not isinstance(cards, list):
        raise ValueError("场景卡文件缺少scenario_cards数组。")
    return cards


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args()
    if args.limit is not None and args.limit <= 0:
        print("批量分析失败：--limit必须大于0。", file=sys.stderr)
        return 1
    if args.delay_seconds < 0:
        print("批量分析失败：--delay-seconds不能小于0。", file=sys.stderr)
        return 1

    try:
        cards = load_scenario_cards(args.scenario_cards)
        settings = DeepSeekSettings.from_environment()
        extractor = DeepSeekExtractor(settings)
    except (ConfigurationError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"批量分析失败：{exc}", file=sys.stderr)
        return 1

    completed = 0
    skipped = 0
    failures: list[dict[str, str]] = []

    for card in cards:
        interview_id = str(card["interview_id"])
        output_path = args.outputs_dir / f"{interview_id}.analysis.json"
        if output_path.exists() and not args.overwrite:
            skipped += 1
            print(f"跳过 {interview_id}：结果已存在。")
            continue
        if args.limit is not None and completed >= args.limit:
            break

        print(f"正在分析 {interview_id}……")
        try:
            transcript = read_transcript(
                args.transcripts_dir / f"{interview_id}.md"
            )
            result = extractor.analyze(
                interview_id=interview_id,
                participant_id=str(card["participant_id"]),
                segment=str(card["segment"]),
                transcript=transcript,
            )
            write_analysis_result(output_path, result)
            completed += 1
            print(
                f"完成 {interview_id}：候选{len(result.candidate_requirements)}条，"
                f"阻断{result.blocked_requirement_count}条，"
                f"耗时{result.metadata.elapsed_ms}ms。"
            )
        except (ExtractionError, OSError, ValueError) as exc:
            failures.append({"interview_id": interview_id, "error": str(exc)})
            print(f"失败 {interview_id}：{exc}", file=sys.stderr)

        if args.delay_seconds and completed:
            time.sleep(args.delay_seconds)

    summary = {
        "model": settings.model,
        "completed": completed,
        "skipped": skipped,
        "failed": len(failures),
        "failures": failures,
    }
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    (args.outputs_dir / "batch_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"批量运行结束：新增{completed}，跳过{skipped}，失败{len(failures)}。")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
