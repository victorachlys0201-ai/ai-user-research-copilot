"""AI用户研究 Copilot 的Streamlit作品集演示界面。"""

from __future__ import annotations

import hashlib
import os
from typing import Any

import altair as alt
import streamlit as st

from src.agent_router import DeepSeekAgentRouter
from src.config import ConfigurationError, DeepSeekSettings
from src.demo_data import (
    apply_pending_decisions,
    evaluation_metric_rows,
    find_cached_answer,
    load_demo_bundle,
    metric_value,
    pending_candidate_key,
    requirement_rows,
)
from src.extractor import DeepSeekExtractor
from src.research_agent import ResearchAgent


st.set_page_config(
    page_title="AI用户研究 Copilot",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_TRANSCRIPT_CHARS = 20_000
MAX_QUESTION_CHARS = 2_000
LIVE_ANALYSIS_LIMIT = 3
LIVE_QUESTION_LIMIT = 10

st.markdown(
    """
    <style>
    .stApp { background: #F7F7F2; }
    [data-testid="stSidebar"] { background: #E9EEE7; }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DDE4DC;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 4px 18px rgba(32, 55, 47, .05);
    }
    .hero {
        padding: 26px 30px;
        border-radius: 18px;
        color: #F8FBF8;
        background: linear-gradient(120deg, #214D40 0%, #356C5B 65%, #668A6E 100%);
        margin-bottom: 18px;
    }
    .hero h1 { margin: 0 0 8px 0; font-size: 2rem; color: #FFFFFF; }
    .hero p { margin: 0; max-width: 760px; color: #E6F1EA; }
    .eyebrow { letter-spacing: .08em; text-transform: uppercase; font-size: .76rem; opacity: .82; }
    .notice {
        border-left: 4px solid #C88A32;
        background: #FFF8EA;
        padding: 12px 15px;
        border-radius: 4px 10px 10px 4px;
        color: #634814;
        margin: 10px 0 18px 0;
    }
    div[data-testid="stButton"] button { border-radius: 9px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def demo_bundle() -> dict[str, Any]:
    return load_demo_bundle()


def initialize_app_state() -> None:
    st.session_state.setdefault("pending_decisions", {})
    st.session_state.setdefault("live_analysis_count", 0)
    st.session_state.setdefault("live_question_count", 0)
    st.session_state.setdefault("uploaded_analysis_record", None)


def load_streamlit_secret() -> None:
    """公开部署支持Streamlit Secrets，本地仍优先使用环境变量。"""

    if os.getenv("DEEPSEEK_API_KEY", "").strip():
        return
    try:
        secret = str(st.secrets.get("DEEPSEEK_API_KEY", "")).strip()
    except Exception:
        secret = ""
    if secret:
        os.environ["DEEPSEEK_API_KEY"] = secret


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hero(title: str, subtitle: str, eyebrow: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def evidence_card(item: dict[str, Any]) -> None:
    with st.container(border=True):
        st.caption(
            f"{item.get('participant_id', '受访者')} · "
            f"{item.get('segment', '—')} · {item.get('interview_id', '—')}"
        )
        st.write(f"“{item.get('quote', '')}”")


def render_agent_result(result: dict[str, Any], *, cached: bool) -> None:
    route_names = {
        "direct": "直接解释",
        "search": "证据检索",
        "aggregate": "确定性统计",
        "combined": "统计 + 证据检索",
        "refuse": "超出范围",
    }
    plan = result["plan"]
    source = "预计算评测结果" if cached else "DeepSeek 实时路由"
    st.caption(
        f"{source} · 处理方式：{route_names.get(plan['route'], plan['route'])} · "
        f"数据范围：{result['data_scope']['participants']} 名受访者 / "
        f"{result['data_scope']['interviews']} 份访谈"
    )
    st.markdown(result["answer"])
    with st.expander("查看处理依据与工具结果"):
        st.write(plan["reasoning_summary"])
        if not plan["tool_calls"]:
            st.caption("本题根据标准需求定义直接回答，未调用工具。")
        for index, call in enumerate(plan["tool_calls"], start=1):
            st.badge(
                f"步骤 {index} · {call['tool_name']}",
                icon=":material/build:",
                color="blue",
            )
        for tool_result in result["tool_results"]:
            if tool_result["tool_name"] == "search_evidence":
                for item in tool_result["items"]:
                    evidence_card(item)
    for limitation in result["limitations"]:
        st.caption(f"局限：{limitation}")


def page_overview(bundle: dict[str, Any]) -> None:
    hero(
        "从访谈原文，到可追溯的产品需求",
        "上传访谈、提取候选需求、跨访谈归并，并通过受约束的研究问答查询统计与用户原声。",
        "AI USER RESEARCH COPILOT · SYNTHETIC DEMO",
    )
    st.warning(
        "当前展示使用12份合成访谈，用于验证产品与技术闭环，不代表真实业务环境效果。",
        icon=":material/science:",
    )
    library = bundle["library"]
    cols = st.columns(4)
    cols[0].metric("访谈", library["interview_count"], "4 类用户")
    rejected = library.get("session_decision_summary", {}).get("rejected", 0)
    cols[1].metric(
        "候选需求",
        library["assigned_mention_count"] + library["unmatched_count"] + rejected,
        "75 段有效证据",
    )
    cols[2].metric("已归并", library["assigned_mention_count"], "12 项标准需求")
    cols[3].metric("待归类", library["unmatched_count"], "保留人工判断")

    st.subheader("研究闭环")
    steps = st.columns(4)
    for column, number, title, copy in zip(
        steps,
        ["01", "02", "03", "04"],
        ["导入与提取", "证据校验", "需求归并", "研究问答"],
        [
            "从逐字稿开放式提取候选需求",
            "每项结论绑定可定位连续原文",
            "归入标准需求，模糊项进入待归类",
            "模型路由，程序统计，答案附证据",
        ],
    ):
        column.markdown(f"**{number}　{title}**")
        column.caption(copy)

    with st.container(border=True):
        st.subheader("当前需求分布")
        rows = requirement_rows(library)
        chart_rows = [
            {
                "需求": f"{row['需求ID']} · {row['标准需求']}",
                "独立用户数": row["独立用户数"],
                "人数": f"{row['独立用户数']} 人",
                "提及数": row["提及数"],
                "覆盖率": row["覆盖率"],
                "主题": row["主题"],
            }
            for row in rows
        ]
        order = [item["需求"] for item in chart_rows]
        max_count = max((item["独立用户数"] for item in chart_rows), default=0)
        base = alt.Chart(alt.Data(values=chart_rows)).encode(
            y=alt.Y(
                "需求:N",
                sort=order,
                axis=alt.Axis(title=None, labelLimit=430, labelFontSize=13),
            ),
            x=alt.X(
                "独立用户数:Q",
                title="独立用户数",
                scale=alt.Scale(domain=[0, max_count + 1]),
                axis=alt.Axis(tickMinStep=1),
            ),
            tooltip=[
                alt.Tooltip("需求:N"),
                alt.Tooltip("独立用户数:Q"),
                alt.Tooltip("提及数:Q"),
                alt.Tooltip("覆盖率:Q", format=".1%"),
                alt.Tooltip("主题:N"),
            ],
        )
        bars = base.mark_bar(color="#356C5B", cornerRadiusEnd=6, size=20)
        labels = base.mark_text(
            align="left", baseline="middle", dx=7, fontSize=13, fontWeight="bold"
        ).encode(text="人数:N")
        st.altair_chart(bars + labels, width="stretch", height=430)

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("为什么可信")
        st.markdown(
            """
            - **原文先行**：引用必须在逐字稿中连续、精确定位
            - **统计确定**：人数、比例与排名由程序计算
            - **边界清晰**：无法可靠匹配的候选不强制归并
            - **过程可见**：回答展示路由、工具、范围与证据
            """
        )
    with right:
        st.subheader("当前评测")
        report = bundle["agent_evaluation_v2"]
        st.metric("需求 ID 召回率", f"{metric_value(report, 'mean_requirement_recall'):.0%}")
        st.metric("RAG Hit@3", f"{metric_value(report, 'rag_hit_at_3'):.0%}")


def render_candidate_requirement(
    candidate: dict[str, Any],
    *,
    card: dict[str, Any],
    requirements: dict[str, dict[str, Any]],
    decision: dict[str, Any] | None = None,
) -> None:
    if decision and decision.get("status") == "assigned":
        requirement_id = decision["requirement_id"]
        requirement = requirements[requirement_id]
        title = f"{requirement_id} · {requirement['name']}"
        status = "Demo预确认"
    elif decision and decision.get("status") == "unmatched":
        title = f"待归类 · {candidate['candidate_id']}"
        status = "待人工处理"
    else:
        title = f"{candidate['candidate_id']} · 开放式候选"
        status = "待审核"

    with st.expander(title):
        color = "green" if status == "Demo预确认" else "orange"
        icon = ":material/check_circle:" if color == "green" else ":material/pending:"
        st.badge(status, color=color, icon=icon)
        st.markdown("**开放式候选需求**")
        st.write(candidate["description"])
        st.markdown("**提取判断依据**")
        st.write(candidate["explanation"])
        if decision:
            st.markdown("**归并判断**")
            st.write(decision.get("reason", "根据预计算演示映射归入该标准需求。"))
            alternatives = decision.get("alternative_requirement_ids", [])
            if alternatives:
                st.caption(f"易混淆或备选需求：{'、'.join(alternatives)}")
        st.caption(
            f"候选编号：{candidate['candidate_id']} · "
            f"表达类型：{candidate['expression_type']}"
        )
        for item in candidate["evidence"]:
            evidence_card({**item, **card})


def page_interviews(bundle: dict[str, Any]) -> None:
    hero(
        "访谈分析",
        "先查看开放式候选如何归入标准需求，也可以试分析一份新的逐字稿。",
        "INTERVIEW ANALYSIS",
    )
    demo_tab, upload_tab = st.tabs(["示例访谈", "单访谈试分析"])
    cards = {item["interview_id"]: item for item in bundle["scenario_cards"]}
    requirements = {
        item["requirement_id"]: item for item in bundle["library"]["requirements"]
    }
    with demo_tab:
        selected_id = st.selectbox(
            "选择访谈",
            list(cards),
            format_func=lambda item: f"{item} · {cards[item]['participant_id']} · {cards[item]['segment']}",
        )
        card = cards[selected_id]
        analysis = bundle["analyses"][selected_id]
        decision_map = {
            item["candidate_id"]: item
            for item in bundle["mappings"][selected_id]["mappings"]
        }
        st.markdown(f"**{card['profile']}**")
        st.caption(f"典型场景：{card['meeting_pattern']}")
        assigned = sum(item["status"] == "assigned" for item in decision_map.values())
        unmatched = sum(item["status"] == "unmatched" for item in decision_map.values())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("候选需求", len(analysis["candidate_requirements"]))
        m2.metric(
            "有效证据",
            sum(len(item["evidence"]) for item in analysis["candidate_requirements"]),
        )
        m3.metric("已归并", assigned)
        m4.metric("待归类", unmatched)
        for candidate in analysis["candidate_requirements"]:
            render_candidate_requirement(
                candidate,
                card=card,
                requirements=requirements,
                decision=decision_map.get(candidate["candidate_id"]),
            )

    with upload_tab:
        st.info(
            "试分析结果只保存在当前浏览器会话，不进入演示需求库。实时分析会将文本发送至"
            "DeepSeek模型服务；请勿上传真实个人信息、商业秘密或其他敏感材料。",
            icon=":material/privacy_tip:",
        )
        source = st.segmented_control(
            "输入方式",
            ["示例逐字稿", "粘贴文本", "上传文件"],
            default="示例逐字稿",
            required=True,
            width="stretch",
        )
        transcript = ""
        if source == "示例逐字稿":
            transcript = bundle["demo_upload"]["transcript"]
            st.text_area(
                "逐字稿预览",
                transcript,
                height=280,
                disabled=True,
                key="demo_transcript_preview",
            )
            participant_id = "DEMO-PM-01"
            segment = "产品经理"
            st.caption("演示角色：DEMO-PM-01 · 产品经理 · 合成数据")
        elif source == "粘贴文本":
            transcript = st.text_area(
                "逐字稿",
                height=280,
                placeholder="访谈员：……\n受访者：……",
                key="live_transcript_text",
                persist_state="session",
            )
        else:
            uploaded = st.file_uploader("选择文件（最大 1 MB）", type=["txt", "md"])
            if uploaded is not None:
                try:
                    transcript = uploaded.getvalue().decode("utf-8")
                    st.text_area("文件预览", transcript, height=220, disabled=True)
                except UnicodeDecodeError:
                    st.error("文件不是 UTF-8 编码，请转换后重新上传。")
        if source != "示例逐字稿":
            col1, col2 = st.columns(2)
            participant_id = col1.text_input(
                "受访者编号", value="DEMO-01", key="live_participant_id"
            )
            segment = col2.selectbox(
                "用户分群",
                ["产品经理", "销售", "咨询顾问", "用户研究员"],
                key="live_segment",
            )

        transcript = transcript.strip()
        if transcript:
            st.caption(f"文本长度：{len(transcript):,}/{MAX_TRANSCRIPT_CHARS:,}字符")
        consent = True
        if source != "示例逐字稿":
            consent = st.checkbox(
                "我了解文本将发送至DeepSeek进行处理，并确认其中不包含敏感信息。",
                key="live_analysis_consent",
            )
            remaining = max(
                0, LIVE_ANALYSIS_LIMIT - st.session_state["live_analysis_count"]
            )
            st.caption(f"当前会话还可进行 {remaining} 次实时逐字稿分析。")

        button_label = "开始演示分析" if source == "示例逐字稿" else "开始实时分析"
        if st.button(button_label, type="primary", width="stretch"):
            if not transcript:
                st.warning("请先输入逐字稿。")
            elif len(transcript) > MAX_TRANSCRIPT_CHARS:
                st.error(f"逐字稿不能超过{MAX_TRANSCRIPT_CHARS:,}字符。")
            elif source == "示例逐字稿":
                st.session_state["uploaded_analysis_record"] = {
                    "fingerprint": text_fingerprint(transcript),
                    "result": bundle["demo_upload"]["analysis"],
                    "source": "precomputed_demo",
                }
            elif not consent:
                st.warning("请先确认第三方模型处理说明。")
            elif st.session_state["live_analysis_count"] >= LIVE_ANALYSIS_LIMIT:
                st.error("当前会话的实时分析次数已用完，可继续使用预计算演示。")
            elif not os.getenv("DEEPSEEK_API_KEY", "").strip():
                st.error("实时分析暂不可用；示例逐字稿无需模型服务即可体验。")
            else:
                try:
                    st.session_state["live_analysis_count"] += 1
                    settings = DeepSeekSettings.from_environment()
                    with st.spinner("正在提取候选需求并校验原文……"):
                        result = DeepSeekExtractor(settings).analyze(
                            interview_id="SESSION-UPLOAD",
                            participant_id=participant_id.strip() or "DEMO-01",
                            segment=segment,
                            transcript=transcript,
                        )
                    st.session_state["uploaded_analysis_record"] = {
                        "fingerprint": text_fingerprint(transcript),
                        "result": result.model_dump(mode="json"),
                        "source": "live_deepseek",
                    }
                except Exception:  # UI边界：不向公开访客暴露供应商响应与内部细节
                    st.error("分析未完成，请稍后重试或使用示例逐字稿。")
                    st.caption("本次尝试已计入当前会话限额。")

        record = st.session_state.get("uploaded_analysis_record")
        if record and transcript and record["fingerprint"] == text_fingerprint(transcript):
            uploaded_analysis = record["result"]
            source_label = (
                "预计算稳定结果"
                if record["source"] == "precomputed_demo"
                else "DeepSeek实时结果"
            )
            st.success(
                f"已生成{len(uploaded_analysis['candidate_requirements'])}条候选需求 · "
                f"{source_label}"
            )
            sample_ids = (
                bundle["demo_upload"]["requirement_ids"]
                if record["source"] == "precomputed_demo"
                else {}
            )
            result_card = {
                "participant_id": participant_id,
                "segment": segment,
                "interview_id": "当前会话",
            }
            for candidate in uploaded_analysis["candidate_requirements"]:
                requirement_id = sample_ids.get(candidate["candidate_id"])
                decision = (
                    {
                        "status": "assigned",
                        "requirement_id": requirement_id,
                        "reason": "该预计算演示候选与标准需求定义一致。",
                        "alternative_requirement_ids": [],
                    }
                    if requirement_id
                    else None
                )
                render_candidate_requirement(
                    candidate,
                    card=result_card,
                    requirements=requirements,
                    decision=decision,
                )
        elif record and transcript:
            st.caption("逐字稿内容已变化，请重新运行分析以查看对应结果。")


def render_pending_workbench(library: dict[str, Any]) -> None:
    st.subheader("待归类工作台")
    summary = library.get(
        "session_decision_summary",
        {"assigned": 0, "rejected": 0, "remaining": library["unmatched_count"]},
    )
    with st.container(horizontal=True):
        st.metric("当前待归类", summary["remaining"], border=True)
        st.metric("本次归入", summary["assigned"], border=True)
        st.metric("本次驳回", summary["rejected"], border=True)

    decisions = st.session_state["pending_decisions"]
    if decisions:
        if st.button(
            "重置本次处理",
            icon=":material/restart_alt:",
            key="reset_pending_decisions",
        ):
            st.session_state["pending_decisions"] = {}
            st.rerun()

    pending = library["unmatched_candidates"]
    if not pending:
        st.success("当前会话中的待归类候选已全部处理。")
    else:
        candidate_map = {pending_candidate_key(item): item for item in pending}
        candidate_keys = list(candidate_map)
        if st.session_state.get("pending_candidate_selector") not in candidate_keys:
            st.session_state.pop("pending_candidate_selector", None)
        selected_key = st.selectbox(
            "选择待处理候选",
            candidate_keys,
            format_func=lambda key: (
                f"{candidate_map[key]['interview_id']} · "
                f"{candidate_map[key]['candidate_description']}"
            ),
            key="pending_candidate_selector",
        )
        candidate = candidate_map[selected_key]
        with st.container(border=True):
            st.badge("待人工处理", color="orange", icon=":material/pending:")
            st.markdown(f"**{candidate['candidate_description']}**")
            st.caption(
                f"{candidate['participant_id']} · {candidate['segment']} · "
                f"{candidate['interview_id']}"
            )
            st.markdown("**未自动归并原因**")
            st.write(candidate["unmatched_reason"])
            alternatives = candidate.get("alternative_requirement_ids", [])
            if alternatives:
                st.caption(f"模型建议复核：{'、'.join(alternatives)}")
            for evidence in candidate["evidence"]:
                evidence_card({**evidence, **candidate})

        action = st.segmented_control(
            "处理方式",
            ["暂时保留", "归入现有标准需求", "驳回候选"],
            default="暂时保留",
            required=True,
            key=f"pending_action_{selected_key}",
            width="stretch",
        )
        requirement_id = ""
        reason = ""
        requirement_map = {
            item["requirement_id"]: item for item in library["requirements"]
        }
        if action == "归入现有标准需求":
            options = list(requirement_map)
            preferred = next(
                (item for item in alternatives if item in requirement_map), options[0]
            )
            requirement_id = st.selectbox(
                "目标标准需求",
                options,
                index=options.index(preferred),
                format_func=lambda item: f"{item} · {requirement_map[item]['name']}",
                key=f"pending_requirement_{selected_key}",
            )
            reason = st.text_input(
                "处理说明（可选）",
                placeholder="说明为什么应归入该标准需求",
                key=f"pending_reason_{selected_key}",
            )
        elif action == "驳回候选":
            reason = st.text_input(
                "驳回说明（可选）",
                placeholder="例如：界面偏好，不构成产品需求",
                key=f"pending_reject_reason_{selected_key}",
            )

        if st.button(
            "确认处理",
            type="primary",
            icon=":material/check:",
            key=f"confirm_pending_{selected_key}",
        ):
            action_map = {
                "暂时保留": "retained",
                "归入现有标准需求": "assigned",
                "驳回候选": "rejected",
            }
            decision = {"action": action_map[action], "reason": reason.strip()}
            if action == "归入现有标准需求":
                if requirement_id not in requirement_map:
                    st.error("目标标准需求不存在。")
                    st.stop()
                decision["requirement_id"] = requirement_id
            st.session_state["pending_decisions"][selected_key] = decision
            st.toast("当前会话中的处理结果已更新。", icon=":material/check_circle:")
            st.rerun()

    if decisions:
        action_names = {
            "assigned": "归入标准需求",
            "rejected": "驳回",
            "retained": "暂时保留",
        }
        history = [
            {
                "候选": key,
                "处理结果": action_names.get(item["action"], item["action"]),
                "标准需求": item.get("requirement_id", "—"),
                "说明": item.get("reason") or "—",
            }
            for key, item in decisions.items()
        ]
        with st.expander("查看本次会话处理记录"):
            st.dataframe(history, hide_index=True, width="stretch")


def page_library(bundle: dict[str, Any]) -> None:
    hero("标准需求库", "按独立用户数比较跨访谈需求，并随时返回支持结论的原文。", "REQUIREMENT LIBRARY")
    library = bundle["library"]
    filter1, filter2 = st.columns(2)
    segments = ["全部"] + list(library["segment_participant_counts"])
    themes = ["全部"] + sorted({item["theme"] for item in library["requirements"]})
    selected_segment = filter1.selectbox("用户分群", segments)
    selected_theme = filter2.selectbox("需求主题", themes)
    segment = None if selected_segment == "全部" else selected_segment
    theme = None if selected_theme == "全部" else selected_theme
    rows = requirement_rows(library, segment=segment, theme=theme)
    display_rows = [
        {**row, "覆盖率": f"{row['覆盖率']:.1%}"}
        for row in rows
    ]
    st.dataframe(display_rows, width="stretch", hide_index=True)
    if not rows:
        st.info("当前筛选条件下没有需求。")
        return
    requirement_map = {item["requirement_id"]: item for item in library["requirements"]}
    selected_requirement = st.selectbox(
        "展开需求证据",
        [row["需求ID"] for row in rows],
        format_func=lambda item: f"{item} · {requirement_map[item]['name']}",
    )
    requirement = requirement_map[selected_requirement]
    st.markdown(f"### {selected_requirement}　{requirement['name']}")
    st.write(requirement["definition"])
    visible_mentions = [
        item for item in requirement["mentions"] if not segment or item["segment"] == segment
    ]
    st.caption(f"当前范围内共 {len(visible_mentions)} 条有效提及。")
    for mention in visible_mentions:
        for item in mention["evidence"]:
            evidence_card({**item, **mention})
    render_pending_workbench(library)


def page_qa(bundle: dict[str, Any]) -> None:
    hero("研究问答", "Single-Agent 选择只读处理方式；统计由程序计算，结论附可追溯证据。", "CONSTRAINED SINGLE-AGENT")
    curated_ids = ["Q005", "Q010", "Q014", "Q019", "Q022", "Q024"]
    examples = {case_id: bundle["agent_runs"][case_id]["question"] for case_id in curated_ids}
    selected = st.selectbox(
        "推荐演示问题",
        list(examples),
        format_func=lambda item: examples[item],
    )
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = examples[selected]
    if st.button("使用这个问题"):
        st.session_state["question_input"] = examples[selected]
    question = st.text_area("向当前研究项目提问", key="question_input", height=100)
    mode = st.segmented_control(
        "运行方式",
        ["稳定演示（使用24条预计算结果）", "实时Agent（需要DeepSeek）"],
        default="稳定演示（使用24条预计算结果）",
        required=True,
        width="stretch",
    )
    if mode.startswith("实时Agent"):
        remaining = max(0, LIVE_QUESTION_LIMIT - st.session_state["live_question_count"])
        st.caption(
            f"问题文本将发送至DeepSeek生成只读处理计划；当前会话还可实时提问{remaining}次。"
        )
    elif st.session_state["pending_decisions"]:
        st.caption("预计算答案基于初始需求库；切换到实时Agent可查询本次会话更新后的需求库。")
    if st.button("生成回答", type="primary", width="stretch"):
        if not question.strip():
            st.warning("请输入问题。")
        elif len(question) > MAX_QUESTION_CHARS:
            st.error(f"问题不能超过{MAX_QUESTION_CHARS:,}字符。")
        elif mode.startswith("稳定演示"):
            cached = find_cached_answer(bundle["agent_runs"], question)
            if cached is None:
                st.warning("这个问题不在预计算评测集中。请选择推荐问题，或切换到实时Agent。")
                st.session_state.pop("agent_result", None)
            else:
                st.session_state["agent_result"] = (cached, True)
        elif not os.getenv("DEEPSEEK_API_KEY", "").strip():
            st.error("实时Agent需要在启动终端设置 DEEPSEEK_API_KEY。")
        elif st.session_state["live_question_count"] >= LIVE_QUESTION_LIMIT:
            st.error("当前会话的实时提问次数已用完，可继续使用预计算问题。")
        else:
            try:
                st.session_state["live_question_count"] += 1
                settings = DeepSeekSettings.from_environment()
                agent = ResearchAgent(
                    router=DeepSeekAgentRouter(settings),
                    requirement_library=bundle["library"],
                )
                with st.spinner("正在选择处理方式并查询研究数据……"):
                    result = agent.run(question)
                st.session_state["agent_result"] = (result.model_dump(mode="json"), False)
            except (ConfigurationError, ValueError, RuntimeError):
                st.error("回答未完成，请稍后重试或使用稳定演示问题。")
                st.caption("本次尝试已计入当前会话限额。")
    if "agent_result" in st.session_state:
        result, cached = st.session_state["agent_result"]
        st.space("small")
        render_agent_result(result, cached=cached)


def page_quality(bundle: dict[str, Any]) -> None:
    hero("质量与迭代", "不只展示平均分，也保留失败案例、修复方式和版本取舍。", "EVALUATION")
    extraction = bundle["extraction_evaluation"]
    mapping = bundle["mapping_evaluation"]
    v1 = bundle["agent_evaluation_v1"]
    v2 = bundle["agent_evaluation_v2"]
    cols = st.columns(4)
    cols[0].metric("有效证据率", "100%", "75 / 75")
    cols[1].metric(
        "可评测候选归并准确率",
        f"{metric_value(mapping, 'mapping_accuracy'):.0%}",
        "41 / 41",
    )
    cols[2].metric("统计准确率", f"{metric_value(v2, 'deterministic_statistic_accuracy'):.0%}", "18 / 18")
    cols[3].metric("RAG Hit@3", f"{metric_value(v2, 'rag_hit_at_3'):.0%}", "+8.3 个百分点")

    st.subheader("指标含义与计算方法")
    st.warning(
        "归并准确率只覆盖41条具有唯一真值标签的候选，不代表61条候选全部经过真值验证。"
        "所有结果均来自合成测试集，不能外推至真实业务环境。",
        icon=":material/info:",
    )
    metric_rows = evaluation_metric_rows(bundle)
    extraction_tab, mapping_tab, agent_tab = st.tabs(
        ["需求提取（4）", "需求归并（2）", "Agent问答（6）"]
    )
    for tab, module in zip(
        [extraction_tab, mapping_tab, agent_tab],
        ["需求提取", "需求归并", "Agent问答"],
    ):
        with tab:
            for row in metric_rows:
                if row["模块"] != module:
                    continue
                with st.expander(f"{row['指标']} · {row['V2结果']}"):
                    st.markdown("**含义**")
                    st.write(row["含义"])
                    st.markdown("**计算方法**")
                    st.write(row["计算方法"])

    st.subheader("Agent Router V1 → V2")
    comparison = [
        {
            "指标": "处理方式选择准确率",
            "V1": f"{metric_value(v1, 'route_accuracy'):.1%}",
            "V2": f"{metric_value(v2, 'route_accuracy'):.1%}",
        },
        {
            "指标": "需求ID召回率",
            "V1": f"{metric_value(v1, 'mean_requirement_recall'):.1%}",
            "V2": f"{metric_value(v2, 'mean_requirement_recall'):.1%}",
        },
        {
            "指标": "RAG Hit@3",
            "V1": f"{metric_value(v1, 'rag_hit_at_3'):.1%}",
            "V2": f"{metric_value(v2, 'rag_hit_at_3'):.1%}",
        },
        {
            "指标": "指定受访者证据召回率",
            "V1": f"{metric_value(v1, 'expected_participant_recall'):.1%}",
            "V2": f"{metric_value(v2, 'expected_participant_recall'):.1%}",
        },
    ]
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.markdown(
        """
        **V2修复了什么**

        1. 明确 N04“行动项提取”和 N07“会后跟踪”的语义边界；
        2. combined 问题先做确定性统计，再根据支持者人数动态提高证据返回下限。

        **保留的失败**　Q010 最终答案与证据正确，但多调用一次统计工具。它影响成本和时延，
        不影响结果正确性，因此不为单条合成用例继续开发 V3。
        """
    )
    with st.expander("查看数据与版本信息"):
        st.write(
            "提取评测、归并评测和Agent评测均使用同一套合成数据。"
            "精确字符串命中用于自动化回归，语义充分性仍需要人工判断。"
        )
        st.json(
            {
                "提取访谈": extraction.get("evaluated_interview_count", 12),
                "Agent用例": v2["case_count"],
                "模型": v2["model"],
                "路由提示词版本": v2["router_prompt_version"],
            }
        )


load_streamlit_secret()
initialize_app_state()
base_bundle = demo_bundle()
effective_library = apply_pending_decisions(
    base_bundle["library"], st.session_state["pending_decisions"]
)
bundle = {**base_bundle, "library": effective_library}
with st.sidebar:
    st.markdown("## AI用户研究 Copilot")
    st.caption("让研究结论回到用户原声")
    page = st.radio(
        "导航",
        ["项目概览", "访谈分析", "标准需求库", "研究问答", "质量与迭代"],
        label_visibility="collapsed",
    )
    st.space("small")
    st.badge("合成演示数据", color="green", icon=":material/science:")
    st.caption("12 份访谈 · 4 类受访者 · 12 项标准需求")
    if os.getenv("DEEPSEEK_API_KEY", "").strip():
        st.success("DeepSeek 已连接")
        st.caption(
            f"实时限额：逐字稿{LIVE_ANALYSIS_LIMIT}次 / 问答{LIVE_QUESTION_LIMIT}次（每会话）"
        )
    else:
        st.info("当前为无密钥演示模式")
    st.caption("上传数据不写入本应用；实时分析会发送至DeepSeek模型服务。")

if page == "项目概览":
    page_overview(bundle)
elif page == "访谈分析":
    page_interviews(bundle)
elif page == "标准需求库":
    page_library(bundle)
elif page == "研究问答":
    page_qa(bundle)
else:
    page_quality(bundle)
