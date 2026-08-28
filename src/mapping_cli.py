"""批量执行标准需求归并，支持断点续跑。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from .config import ConfigurationError, DeepSeekSettings
from .mapper import DeepSeekMapper, MAPPING_PROMPT_VERSION, MappingError
from .models import InterviewAnalysisResult


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量归并候选需求。")
    parser.add_argument("--analyses-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--requirements",
        type=Path,
        default=Path("data/standard_requirements.json"),
    )
    parser.add_argument(
        "--mappings-dir", type=Path, default=Path("outputs/mappings")
    )
    parser.add_argument("--limit", type=int, help="本次最多新归并的访谈数")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    if args.limit is not None and args.limit <= 0:
        print("归并失败：--limit必须大于0。", file=sys.stderr)
        return 1
    if args.delay_seconds < 0:
        print("归并失败：--delay-seconds不能小于0。", file=sys.stderr)
        return 1

    try:
        standard_requirements = json.loads(
            args.requirements.read_text(encoding="utf-8")
        )
        settings = DeepSeekSettings.from_environment()
        mapper = DeepSeekMapper(settings)
        analysis_paths = sorted(args.analyses_dir.glob("INT-*.analysis.json"))
        if not analysis_paths:
            raise ValueError("未找到INT-*.analysis.json结果文件。")
    except (ConfigurationError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"归并失败：{exc}", file=sys.stderr)
        return 1

    completed = 0
    skipped = 0
    failures: list[dict[str, str]] = []
    args.mappings_dir.mkdir(parents=True, exist_ok=True)

    for analysis_path in analysis_paths:
        interview_id = analysis_path.name.removesuffix(".analysis.json")
        mapping_path = args.mappings_dir / f"{interview_id}.mapping.json"
        if mapping_path.exists() and not args.overwrite:
            skipped += 1
            print(f"跳过 {interview_id}：归并结果已存在。")
            continue
        if args.limit is not None and completed >= args.limit:
            break

        print(f"正在归并 {interview_id}……")
        try:
            analysis = InterviewAnalysisResult.model_validate_json(
                analysis_path.read_text(encoding="utf-8")
            )
            result = mapper.map_interview(
                analysis=analysis,
                standard_requirements=standard_requirements,
            )
            mapping_path.write_text(
                result.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            completed += 1
            assigned = sum(item.status == "assigned" for item in result.mappings)
            unmatched = sum(item.status == "unmatched" for item in result.mappings)
            print(
                f"完成 {interview_id}：归并{assigned}条，待归类{unmatched}条，"
                f"耗时{result.metadata.elapsed_ms}ms。"
            )
        except (MappingError, OSError, ValueError, ValidationError) as exc:
            failures.append({"interview_id": interview_id, "error": str(exc)})
            print(f"失败 {interview_id}：{exc}", file=sys.stderr)

        if args.delay_seconds and completed:
            time.sleep(args.delay_seconds)

    summary = {
        "model": settings.model,
        "prompt_version": MAPPING_PROMPT_VERSION,
        "completed": completed,
        "skipped": skipped,
        "failed": len(failures),
        "failures": failures,
    }
    (args.mappings_dir / "mapping_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"归并结束：新增{completed}，跳过{skipped}，失败{len(failures)}。")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
