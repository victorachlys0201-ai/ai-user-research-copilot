"""不依赖Agent路由，单独评测本地需求召回Hit@3。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .research_tools import ResearchTools


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评测本地需求检索Hit@3。")
    parser.add_argument("--cases", type=Path, default=Path("eval/query_cases.json"))
    parser.add_argument(
        "--library", type=Path, default=Path("outputs/requirement_library.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/retrieval_evaluation.json")
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    try:
        cases_payload = json.loads(args.cases.read_text(encoding="utf-8"))
        library = json.loads(args.library.read_text(encoding="utf-8"))
        tools = ResearchTools(library)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"检索评测失败：{exc}", file=sys.stderr)
        return 1

    case_results = []
    for case in cases_payload["cases"]:
        if case["expected_route"] != "search":
            continue
        retrieved = tools.rank_requirement_ids(case["question"], top_k=3)
        expected = set(case.get("expected_requirement_ids", []))
        hit = bool(set(retrieved) & expected)
        case_results.append(
            {
                "case_id": case["case_id"],
                "question": case["question"],
                "expected_requirement_ids": sorted(expected),
                "retrieved_requirement_ids": retrieved,
                "hit_at_3": hit,
            }
        )
    hit_count = sum(item["hit_at_3"] for item in case_results)
    report = {
        "test_set_version": cases_payload.get("version"),
        "evaluation_method": "local_tfidf_pure_search_hit_at_3_v1",
        "hit_at_3": round(hit_count / len(case_results), 4) if case_results else None,
        "hit_count": hit_count,
        "case_count": len(case_results),
        "case_results": case_results,
        "data_origin": "synthetic_demo",
        "scope_note": (
            "仅评测纯search用例；combined用例的检索目标必须先由确定性统计产生，"
            "在端到端Agent评测中检查。"
        ),
    }
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"检索评测完成：Hit@3 {hit_count}/{len(case_results)} "
        f"({report['hit_at_3'] * 100:.1f}%)。"
    )
    for item in case_results:
        if not item["hit_at_3"]:
            print(
                f"未命中 {item['case_id']}：实际{item['retrieved_requirement_ids']}，"
                f"预期{item['expected_requirement_ids']}。"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
