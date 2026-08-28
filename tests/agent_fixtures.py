from __future__ import annotations


LIBRARY = {
    "version": "1.0",
    "data_origin": "synthetic_demo",
    "review_policy": "test-policy",
    "participant_count": 3,
    "interview_count": 3,
    "segment_participant_counts": {"产品经理": 3},
    "assigned_mention_count": 4,
    "unmatched_count": 0,
    "requirements": [
        {
            "requirement_id": "N04",
            "theme": "内容理解与证据",
            "name": "决策、行动项及负责人提取",
            "definition": "识别行动项、负责人和截止时间。",
            "unique_participant_count": 2,
            "mention_count": 2,
            "coverage": {"numerator": 2, "denominator": 3, "rate": 0.6667},
            "segment_distribution": {"产品经理": 2},
            "mentions": [
                {
                    "interview_id": "INT-A",
                    "participant_id": "P-A",
                    "segment": "产品经理",
                    "candidate_id": "CR-001",
                    "candidate_description": "提取行动项和负责人",
                    "evidence": [
                        {
                            "quote": "我希望自动列出行动项和负责人。",
                            "start_char": 4,
                            "end_char": 20,
                            "status": "valid",
                        }
                    ],
                },
                {
                    "interview_id": "INT-B",
                    "participant_id": "P-B",
                    "segment": "产品经理",
                    "candidate_id": "CR-001",
                    "candidate_description": "明确任务截止时间",
                    "evidence": [
                        {
                            "quote": "任务需要有负责人和截止时间。",
                            "start_char": 5,
                            "end_char": 19,
                            "status": "valid",
                        }
                    ],
                },
            ],
        },
        {
            "requirement_id": "N07",
            "theme": "后续工作流自动化",
            "name": "会后待办提醒与进度跟踪",
            "definition": "提醒负责人并跟踪行动项完成状态。",
            "unique_participant_count": 2,
            "mention_count": 2,
            "coverage": {"numerator": 2, "denominator": 3, "rate": 0.6667},
            "segment_distribution": {"产品经理": 2},
            "mentions": [
                {
                    "interview_id": "INT-B",
                    "participant_id": "P-B",
                    "segment": "产品经理",
                    "candidate_id": "CR-002",
                    "candidate_description": "行动项到期提醒",
                    "evidence": [
                        {
                            "quote": "临近截止时间时提醒负责人。",
                            "start_char": 30,
                            "end_char": 43,
                            "status": "valid",
                        }
                    ],
                },
                {
                    "interview_id": "INT-C",
                    "participant_id": "P-C",
                    "segment": "产品经理",
                    "candidate_id": "CR-001",
                    "candidate_description": "跟踪任务完成状态",
                    "evidence": [
                        {
                            "quote": "记录下来以后还是没人跟进。",
                            "start_char": 2,
                            "end_char": 16,
                            "status": "valid",
                        }
                    ],
                },
            ],
        },
    ],
    "unmatched_candidates": [],
}
