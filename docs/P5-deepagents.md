# P5 DeepAgents 学习说明（面向 Python 初学者）

本文件只讲一件事：**这次接入 DeepAgents 到底写了什么代码、框架替我们做了什么、哪些地方值得自己手写**。

> 状态：**实验性功能（experimental），不接入默认业务流程，不阻塞主项目交付。**
>
> 真实任务验收记录（如实留存）：
>
> | 轮次 | 结果 | LLM/Embedding/Rerank | 有效课程引用 | 结论 |
> | --- | --- | --- | --- | --- |
> | P5.1 | `partial` | 8 / 4 / 4 | 0 | 子智能体 3 次模型调用先用尽，证据未进入报告 |
> | P5.2 | `failed` | 9 / 2 / 2 | 0 | 图递归上限触发 `GraphRecursionError`，报告被整体丢弃 |
>
> - 两轮均未达到「完整学习报告 + 至少 3 处语义正确引用」的验收标准；
> - 流式快照回收（把已产出报告救回来）只完成离线验证，未在真实链路复跑；
> - 主链路（`/api/v2/qa`、`/api/v2/agent/run`）不受影响，DeepAgents 仅保留独立接口 `/api/v2/agent/deep`。
> - 历史产物：`data/deepagent_runs/p52_real_run.json`（P5.2 失败现场）；
>   P5.1 的原始 JSON 因脚本同名输出已被覆盖，其指标以上表与本文件记录为准。

---

## 1. 新增 / 修改的文件分别负责什么

| 文件 | 作用 | 一句话理解 |
| --- | --- | --- |
| `src/studylens/agent/deep_agent.py` | 新增 | DeepAgents 主 Agent + 资料研究 SubAgent 的组装、证据账本、预算、引用审计、状态判定 |
| `src/studylens/agent/tools.py` | 修改 | 只读课程工具加上 `data_source` 绑定、预算拦截、证据全局编号 |
| `src/studylens/api/schemas.py` | 修改 | 新增 `DeepAgentRunRequest` / `DeepAgentRunResponse` 等请求响应模型 |
| `src/studylens/api/agent.py` | 修改 | 新增 `POST /api/v2/agent/deep` 入口，把业务异常映射成 400 / 503 |
| `test/agent/test_deep_agent.py` | 新增 | 离线验收：组装、参数绑定、证据追踪、无证据、工具失败、预算耗尽、异常 |
| `test/api/test_agent_api.py` | 修改 | 新增 `/deep` 路由测试，并确认 `/run` 旧路由仍然存在 |

`src/studylens/agent/graph.py`、`nodes.py`、`state.py` **没有改动**，原有 LangGraph Agent 作为对照基线保留。

---

## 2. 整个执行流程

```mermaid
flowchart TD
    A[POST /api/v2/agent/deep] --> B[run_deep_task]
    B --> C{data_source=multimodal?}
    C -- 是 --> D[检查多模态索引 multimodal_status]
    D -- 不可用 --> E[直接返回 index_unavailable, 不调模型]
    D -- 可用 --> F[构建预算 ToolBudget + 证据账本 EvidenceCollector]
    C -- 否 --> F
    F --> G[build_deep_agent: create_deep_agent]
    G --> H[主 Agent: TodoList 规划 -> task 委派 -> 写报告]
    H --> I[SubAgent: 调用只读课程工具检索]
    I --> J[工具层: 预算拦截 -> RetrievalService -> 证据登记全局编号]
    J --> K[证据回到主 Agent 上下文]
    H --> L[最终报告文本]
    L --> M[audit_citations: 只保留可核验的 资料N]
    M --> N[推导 status / citation_status 并返回]
```

关键点：**子智能体的检索证据不是靠自然语言摘要回到主 Agent，而是在工具层就已经登记进共享账本**，
因此报告里的 `[资料1]`、`[资料2]` 一定能在响应的 `evidence` 里找到对应片段与时间戳。

---

## 3. 核心入口函数与调用关系

```text
api/agent.py::run_deep                 # HTTP 边界：参数校验已由 Pydantic 完成
└── agent/deep_agent.py::run_deep_task  # 业务编排：预算、证据、审计、状态
    ├── resolve_data_source            # asr / multimodal 二选一，非法值直接报错
    ├── multimodal_status              # 多模态索引是否可用（不可用就早退）
    ├── ToolBudget                     # 共享工具预算 + 墙钟超时
    ├── EvidenceCollector              # 共享证据账本（按 chunk_id 去重、全局编号）
    ├── build_deep_agent               # 真正调用官方 create_deep_agent
    │   ├── _import_create_deep_agent  # 延迟导入，未安装时抛 DeepAgentsUnavailable
    │   ├── build_deep_tools           # 复用 build_course_tools，注入预算与账本
    │   └── build_research_subagent    # SubAgent spec（自带预算 Middleware）
    ├── agent.invoke(...)              # 框架负责工具循环、子智能体调度、上下文压缩
    └── audit_citations                # [资料N] 只认「编号有效 + 课程匹配 + 文本非空」
```

---

## 4. 官方框架替我们实现了什么

| 能力 | 谁实现的 | 说明 |
| --- | --- | --- |
| 工具调用循环（模型 → 工具 → 模型） | `langchain.agents.create_agent` | 我们只提供工具和 prompt |
| 任务规划 `write_todos` | `langchain.agents.middleware.TodoListMiddleware` | 通过 `middleware=` 挂上即可 |
| 主 Agent ↔ 子智能体调度 | `deepagents` 的 `SubAgentMiddleware` + `task` 工具 | 我们只写 SubAgent 的 spec |
| 上下文压缩 / 超长对话截断 | `deepagents` 的 Summarization Middleware | 默认装配，不用自己写 |
| 工具调用上限 / 模型调用上限 | `ToolCallLimitMiddleware` / `ModelCallLimitMiddleware` | 框架中间件，在执行前拦截 |
| 文件工具与执行环境 | `deepagents` 的 `FilesystemMiddleware` + `StateBackend` | 默认是**进程内状态**，不落磁盘；`execute` 在非 sandbox 后端会直接报错 |
| 图执行、状态、检查点 | `langgraph` | 我们只传 `recursion_limit` |

---

## 5. 哪些是业务代码，哪些是框架能力

**业务代码（我们自己写、也只有我们知道）**

- 课程范围绑定：`course_id` 不作为工具参数暴露，模型无法跨课程检索；
- 数据来源与检索模式的区分与继承：`mode` / `data_source` 在构建工具时固定；
- 证据账本 `EvidenceCollector`：让子智能体的证据可被主智能体引用；
- 共享预算 `ToolBudget`：主 Agent 与 SubAgent 共用同一份工具预算；
- 引用审计与执行状态：`completed / partial / insufficient / failed / budget_exhausted`；
- 报告写作规范（在 `LEARNING_AGENT_PROMPT` 里）：区分课程原文与「模型补充」。

**框架能力（不要重写）**

- Agent 主循环、子智能体协议、待办规划、上下文压缩、并行工具调用；
- 模型与工具的调用边界、错误重试、middleware 生命周期。

---

## 6. 最值得亲自手写的三段核心代码

### 6.1 共享证据账本（解决「子智能体证据不可核验」）

```python
class EvidenceCollector:
    def __init__(self):
        self._items = []
        self._index = {}
        self._lock = threading.Lock()

    def register(self, evidence):
        registered = []
        for item in evidence or []:
            key = str(item.get("chunk_id") or id(item))
            with self._lock:
                position = self._index.get(key)
                if position is None:
                    self._items.append(dict(item))
                    position = len(self._items)
                    self._index[key] = position
                merged = dict(self._items[position - 1])
            merged["rank"] = position
            registered.append(merged)
        return registered
```

为什么必须自己写：`chunk_id` 去重 + 全局递增编号，才能保证多轮工具调用之后
`[资料N]` 与响应 `evidence[N-1]` 一一对应。

### 6.2 执行前预算拦截（而不是执行后再统计）

```python
def _run_tool(tool_name, on_event, event_payload, func, *args, budget=None, collector=None, **kwargs):
    if budget is not None:
        reason = budget.acquire()
        if reason is not None:
            _emit(on_event, "blocked", tool_name, {"reason": reason})
            return _to_json({"ok": False, "status": reason, "error": f"工具调用被预算拦截：{reason}"})

    payload = func(*args, **kwargs)
    if collector is not None and payload.get("evidence"):
        payload["evidence"] = collector.register(payload["evidence"])
    return _to_json(payload)
```

要点：`acquire()` 在**调用检索服务之前**执行，超预算/超时根本不会打 Milvus，也不会产生 Embedding 费用。

### 6.3 SubAgent spec（预算必须显式挂上）

```python
return {
    "name": RESEARCH_SUBAGENT_NAME,
    "description": "在指定课程资料中检索知识点并返回可核验证据……",
    "system_prompt": RESEARCH_SUBAGENT_PROMPT,
    "tools": list(tools),                 # 与主 Agent 共用同一批工具实例
    "middleware": [
        ToolCallLimitMiddleware(run_limit=DEEP_MAX_TOOL_CALLS, exit_behavior="continue"),
        ModelCallLimitMiddleware(run_limit=DEEP_SUBAGENT_MAX_MODEL_CALLS, exit_behavior="end"),
    ],
}
```

初学者最容易踩的坑：**SubAgent 不会继承主 Agent 的 middleware**。
不显式挂预算，子智能体就是一条不受限制的执行通道。

---

## 7. 5 道与本阶段相关的面试题

**1）DeepAgents 的 `create_deep_agent` 和直接用 `create_agent` 有什么区别？**
`create_agent` 只提供「模型 + 工具」的循环；`create_deep_agent` 在其上装配了文件系统工具、
子智能体（`task` 工具）、摘要压缩等一整套 Middleware，把「规划 - 委派 - 压缩上下文」变成默认能力。

**2）为什么要给 SubAgent 单独挂预算 Middleware？**
预算中间件的计数存在各自 Agent 的 state 里，父 Agent 的 middleware 不会下发给子 Agent；
不显式挂载，子智能体的模型/工具调用就不受上限约束。我们在工具层再加一层共享预算，兜住这个缺口。

**3）子智能体的检索证据为什么不能只靠自然语言摘要返回？**
摘要不可核验：父图看不到子图的工具消息，无法证明某句话来自课程原文。
在工具层登记证据并分配全局 `rank`，才能让引用与原始 chunk_id、起止时间、模态一一对应。

**4）`course_id` 为什么不放进工具参数？**
放进参数就等于把「能访问哪些数据」交给模型决定。正确做法是服务端在构建工具时把课程 ID 闭包进去，
模型只能决定「问什么」，不能决定「查谁」。

**5）多模态索引不可用时应该怎么办？**
明确返回 `index_unavailable`（API 层表现为 503 或业务状态字段），**不能**静默回落到 ASR 集合，
否则用户以为看到的是画面证据，实际是语音文本，评估结论会被污染。

---

## 8. 当前实现的已知限制

- 未安装 `deepagents`：真实框架的组装参数已按源码签名核对，但运行时行为尚未在真实环境验证；
- 模型调用次数无法做「跨 Agent 单一计数器」的硬上限，靠两个 Agent 各自的 `ModelCallLimitMiddleware`
  加上共享工具预算间接约束；
- 墙钟超时是在工具执行前检查的，无法中断正在进行的一次模型请求；
- 报告里「哪些是模型补充内容」目前靠 prompt 约束，没有结构化字段强校验。
