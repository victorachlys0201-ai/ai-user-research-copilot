# Day 3：标准需求归并与需求库

## 1. 阶段目标

将Day 2生成的开放候选需求受约束地归入12项标准需求；无法可靠匹配的候选进入
待归类。归并完成后，用确定性程序生成独立用户数、提及数、覆盖率、分群分布和
原文证据列表。

本阶段不做开放式聚类，不允许模型自动创建新的正式需求分类。

## 2. 处理链路

```mermaid
flowchart TD
    A[开放候选需求] --> B[读取12项标准需求及边界]
    B --> C[DeepSeek受约束归并]
    C --> D{本地Schema和ID校验}
    D -- 无效 --> E[有限次数重试]
    D -- 有效 --> F{assigned或unmatched}
    F -- assigned --> G[进入标准需求库]
    F -- unmatched --> H[进入待归类]
    G --> I[确定性统计]
    H --> I
```

## 3. 归并输出

每个候选包含：

- `status`：`assigned`或`unmatched`；
- `requirement_id`：已归并时必须是N01至N12之一；
- `reason`：说明候选目标与标准需求边界；
- `alternative_requirement_ids`：最多两个易混淆需求。

产品不展示不可验证的模型置信度百分比。可靠性通过原文证据、归并理由、备选需求、
待归类状态和离线评测共同表达。

## 4. Demo审核策略

PRD要求只有人工确认的候选才能进入正式需求库。当前后端阶段还没有人工审核页面，
因此仅为验证合成数据的端到端闭环，暂时将证据有效且状态为`pending`的候选标记为
`synthetic_demo_auto_accept`。需求库会明确显示该策略，不伪装成真实用户审核。

正式Demo加入审核页面后，必须以用户的确认、修改或驳回结果替换该策略。

## 5. 执行归并

在项目根目录、已设置`DEEPSEEK_API_KEY`的PowerShell中运行：

```powershell
python -m src.mapping_cli
```

程序顺序处理12份访谈，已经存在的归并结果自动跳过。中途失败时重新执行同一命令
即可继续。归并结果写入`outputs/mappings/`。

## 6. 生成需求库

归并全部完成后运行：

```powershell
python -m src.aggregate_cli
```

该步骤不调用模型、不产生API费用，输出：

- `outputs/requirement_library.json`：机器可读需求库；
- `outputs/requirement_library.md`：需求分布、覆盖率和待归类清单。

## 7. 归并评测

```powershell
python -m src.mapping_eval_cli
```

该步骤同样完全离线，输出：

- `outputs/mapping_evaluation.json`；
- `outputs/mapping_evaluation.md`。

归并准确率只在能够通过预置原文证据唯一关联到标准需求的候选上计算。没有精确标签
的额外候选只报告归并或待归类数量，不自动判错。

## 8. 验收标准

1. 12份访谈均生成归并结果；
2. 每个可归并候选恰好出现一次，不允许漏项或重复；
3. assigned只能引用现有标准需求ID；
4. unmatched不得伪造标准需求ID；
5. 需求归并准确率达到PRD设定的85%；
6. 独立用户数、提及数、覆盖率和分群分布全部由程序计算；
7. 待归类不进入标准需求排名；
8. 所有统计仍能返回候选需求和受访者原文。

## 9. V1至V2归并迭代

V1在41条有精确标签的候选上达到100%归并准确率，但对没有精确标签的额外候选
偏向强制归并，18/20被归入标准需求。人工边界审计发现：通用可检查性、AI归并
理由，以及同时涉及权限和保留规则的复合候选被过度解释。

V2不修改真值和已有候选，而是收紧归并规则：

1. 只有一个标准需求能够完整解释主要用户目标时才允许assigned；
2. 包含两个独立标准目标的候选进入待归类，并展示备选需求；
3. 通用质量原则、AI可解释性和人工最终确认不再向相邻需求扩张；
4. N05必须包含原文、来源或上下文追溯任务；
5. N06必须包含跨会议查找、比较、关联或变化追踪任务。

V1结果保存在`outputs/mappings_v1/`、`outputs/mapping_evaluation_v1.md`和
`outputs/requirement_library_v1.md`，用于与V2进行同测试集对比。
