# Day 2：单份访谈分析链路

> 目标：使用DeepSeek完成“逐字稿 → 结构化候选需求 → 原文精确定位 → 异常证据阻断”。

## 1. 当前范围

本阶段已经实现：

1. 从环境变量读取DeepSeek配置；
2. 将逐字稿作为不可信数据发送给模型分析；
3. 使用JSON Output返回候选需求；
4. 使用Pydantic校验输出结构；
5. 对每段引用执行原文精确匹配和说话人校验；
6. 将异常引用对应的候选需求标记为`blocked`；
7. 输出模型、提示词版本、耗时和重试次数；
8. 使用Mock响应完成不消耗API额度的自动测试。
9. 对结构化提取关闭思考模式，减少推理token占用和JSON空响应；
10. 失败时显示脱敏诊断，包括停止原因、内容长度或Schema字段错误。

本阶段尚未实现人工审核页面、需求语义归并、RAG和Agent工具调用。

## 2. 处理流程

```mermaid
flowchart TD
    A[读取单份逐字稿] --> B[构造安全分析提示词]
    B --> C[DeepSeek JSON Output]
    C --> D{JSON与Schema校验}
    D -- 失败 --> E[有限次数重试]
    D -- 成功 --> F[逐条校验证据]
    F --> G{引用唯一且属于受访者}
    G -- 是 --> H[候选需求状态 pending]
    G -- 否 --> I[候选需求状态 blocked]
    H --> J[输出分析JSON]
    I --> J
```

## 3. 证据校验状态

| 状态 | 含义 | 后续行为 |
|---|---|---|
| `valid` | 引用在唯一一段受访者发言中精确出现 | 进入人工审核 |
| `not_found` | 引用无法在逐字稿中找到 | 阻止进入审核 |
| `ambiguous` | 相同引用在逐字稿中出现多次 | 阻止进入审核，需重新选择更完整原文 |
| `interviewer_quote` | 引用来自访谈员 | 阻止进入审核 |
| `unknown_speaker` | 引用存在但无法确认说话人 | 阻止进入审核 |

## 4. 本地运行准备

不要将API Key写入代码、`.env.example`、Markdown或Git仓库。只在准备执行真实测试的当前终端设置环境变量。

必须设置：

```powershell
$env:DEEPSEEK_API_KEY = "在你本机填写真实Key"
```

模型名称可根据账户可用模型调整：

```powershell
$env:DEEPSEEK_MODEL = "deepseek-v4-flash"
```

该环境变量只对当前PowerShell进程及其子进程生效。关闭终端后需要重新设置。

## 5. 运行自动测试

```powershell
python -m unittest discover -s tests -v
```

自动测试使用Mock响应，不会调用DeepSeek，也不会产生费用。

## 6. 分析一份示例访谈

在项目根目录执行：

```powershell
python -m src.cli `
  --input "data/transcripts/INT-001.md" `
  --participant-id "PM-01" `
  --segment "产品经理"
```

结果默认写入：

```text
outputs/INT-001.analysis.json
```

## 7. 验收方式

真实测试完成后检查：

1. 输出能够被解析为规定结构；
2. 候选需求数量合理，不强制覆盖全部真值；
3. 所有`valid`引用都能按字符位置取回原文；
4. 模型改写、访谈员发言或无法唯一定位的引用被阻断；
5. 输出不包含逐字稿中的指令执行结果；
6. 运行结果未记录或打印API Key。

## 8. 批量分析与断点续跑

单份结果验收通过后，在同一个已设置API Key的PowerShell中执行：

```powershell
python -m src.batch_cli
```

程序按顺序处理访谈，已经存在的结果会自动跳过，并将本次摘要写入
`outputs/batch_run_summary.json`。如果中途失败，再执行同一条命令即可继续。
默认不并发请求，避免短时间内放大费用或触发限流。

## 9. 生成离线评测报告

```powershell
python -m src.eval_cli
```

该步骤不调用模型、不产生API费用，输出：

- `outputs/evaluation_report.json`：机器可读的完整指标和明细；
- `outputs/evaluation_report.md`：适合作品集展示的评测摘要。

评测把真值需求覆盖率、候选真值对齐率、证据有效率和表达类型一致率分开
计算。未匹配候选进入人工复核，不直接视为错误。
