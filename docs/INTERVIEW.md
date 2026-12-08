# StudyLens-AI 面试准备（基于真实源码）

> 所有内容对应仓库里实际存在的代码与真实执行记录；未实现的部分不会出现在答案里。
> 英文术语后括号内为中文近似读法。

## 1. 三档项目介绍

### 30 秒

我做了一个课程视频学习平台 StudyLens-AI：把课程视频转成带时间轴的文本证据——语音走本地 Whisper，画面文字走关键帧 + OCR——再做切片、向量化入 Milvus，提供 RAG 问答。回答必须带 `[资料N]` 引用和视频起止秒数，点一下就能跳回原视频核对。检索支持向量、BM25、混合和加重排四种模式，另外还做了一个 LangGraph Agent 和三个学习技能。

### 1 分钟

这个项目解决「看完课记不住、找不到原话、不知道出处在第几分钟」。写路径：上传视频→FFmpeg 抽音频→faster-whisper 转录（带片段起止时间）→合并切片→批量 Embedding→写入 Milvus ASR 集合，重复入库会被拒绝。多模态是另一条离线脚本链路：关键帧采样去重→远程 OCR→按时间窗口把语音和画面文字融合→切片→写入独立的多模态集合；OCR 是可选步骤，不配就只走 ASR 快路径。

读路径：问题先确定数据来源（asr / multimodal）和检索模式（dense / bm25 / hybrid / hybrid_rerank），按 `course_id` 过滤召回，RRF 融合后可选重排，得到 Top-5 证据；证据本身带来源、起止时间和模态/帧信息，LLM 只负责基于这些证据写答案，最后做引用审计——编号越界或跨课程的引用会被剔除。资料不足时直接拒答，不调用 LLM。

我做了 12 题人工标注的四组对比实验，混合检索 + 重排的 Recall@5 从 0.50 提升到 0.85，但我在报告里明确写了：切片粒度也变了，不能把提升全归给 OCR。

### 3 分钟

（在 1 分钟基础上补充：）

1. **工程约束**：所有对外能力只读，课程 ID 由服务端绑定，模型参数里没有 `course_id`；工具调用、模型调用、执行时间都有预算，超限前拦截而不是事后统计。
2. **证据可追踪**：`Evidence` 与 `Citation` 是一等数据结构，多模态证据会带 `modalities / frame_ids / frame_timestamps / ocr_covered / window_id`，引用就是证据本身，不是模型复述。
3. **Agent 层**：LangGraph 六节点（planner/executor/verifier/supplement/writer/audit）；executor 内部是 LangChain `create_agent` + `ToolCallLimitMiddleware` / `ModelCallLimitMiddleware`；证据覆盖率不足会补充检索，最多两轮。
4. **Skills**：三个 SKILL.md（课程总结、面试题、练习题），显式加载，把步骤和证据约束拼进任务；技能只是约束文件，不执行代码，检索仍走同一套只读工具。
5. **MCP**：用官方 mcp 1.30 的 FastMCP 起 stdio Server，暴露 4 个只读课程工具，`langchain-mcp-adapters` 的 Client 能真实握手、发现并调用；参数校验和课程绑定在 catalog 层，Server 只做协议适配。
6. **测试**：532 个后端测试 + 90 subtests 全离线（Mock / SQLite 内存库 / 临时目录），不碰真实 MySQL/Milvus 和付费 API；Ruff 通过；前端 typecheck + build 通过。

## 2. 完整业务流程

```text
写（上传后台任务，默认只做 ASR）：
  上传 → 建任务(202) → 后台认领 → FFprobe/FFmpeg → Whisper 转录(缓存)
  → 合并切片 → 批量 Embedding → Milvus(ASR 集合) → 状态落库

写（多模态，离线脚本，未接入上传任务）：
  关键帧(可选) → OCR(可选) → ASR+OCR 时间对齐融合 → Document → 切片
  → 批量 Embedding → Milvus(多模态集合)

读：问题 → data_source 校验 → 集合就绪检查 → 按课程过滤检索
   → RRF/重排 → Top-5 Evidence → 上下文 → LLM → 引用审计 → 回答+时间戳
```

> 面试时如实说明：多模态链路是真跑通的（41 切片入库 + 四组评估），但入口是脚本而不是上传即自动生成索引；这是有意的取舍——OCR 单帧耗时长，不适合塞进上传后台任务。

## 3. 模块与核心函数调用关系

```text
api/courses.py::upload_course → BackgroundTasks → tasks.py 任务认领
  → pipeline.py::process_video
      → media/ (FFprobe/FFmpeg) → asr/ (faster-whisper)
      → ocr/pipeline.py::run_video_ocr（可选，配置指纹缓存）
      → rag/fusion.py::build_learning_contexts → to_documents → build_chunks
      → rag/ingestion.py (Embedding + 入库)

api/qa.py::answer
  → rag/retrieval_service.py::RetrievalService.search
      → rag/multimodal_store.py::resolve_data_source（来源与模式分开）
      → rag/retriever.py::retrieve / multimodal_status
      → rag/hybrid_retriever.py（RRF + reranker）
      → evidence.py::Evidence.from_record
  → rag/qa.py 构建上下文 → LLM
  → evidence.py::extract_citations（引用必须落在候选范围内）

api/agent.py::run
  → agent/skills.py::resolve_skill / apply_skill
  → agent/graph.py::run_agent_task → build_agent_graph
      → nodes.py::make_planner / make_executor / verify_node / make_supplement / make_writer / audit_node
      → agent/tools.py::build_course_tools（course_id/mode/data_source 构建期绑定）
  → agent/state.py::evidence_to_dict / merge_evidence

api/agent.py::run_deep（实验性）
  → agent/deep_agent.py::run_deep_task → build_deep_agent(create_deep_agent)
      → BudgetGroup（按角色拆预算）/ EvidenceCollector / read_collected_evidence

mcp/server.py::build_server → mcp/catalog.py::call_course_tool → agent/tools.py（复用）
```

## 4. 20 个高频面试问题

**RAG / 检索**

1. **为什么不用纯向量检索？**
   课程里有大量专有名词、参数名、路径（`jq_schema`、`JSONLoader`），纯向量对精确字符串不敏感。BM25 补关键词，RRF 融合两路排名，重排再按语义精修；实测 C 组（ASR+Hybrid Rerank）Recall@5 0.85，明显高于 A 组纯向量 0.50。

2. **RRF 是什么，为什么不直接加权分数？**
   RRF（Reciprocal Rank Fusion，倒数排名融合）只用排名：`score = Σ 1/(k+rank)`。向量相似度和 BM25 分数量纲不同，直接加权需要归一化且不稳定；用排名融合不需要调权重。项目里 k=60、候选 10。

3. **Reranker 解决什么问题？**
   召回阶段追求快和全，排序不一定准。重排模型对「问题-片段」逐对打分，把真正相关的往前挪。项目里 D 组 MRR 0.85 高于 B 组 0.6233，说明重排把正确证据的位次提上来了。

4. **为什么区分「数据来源」和「检索模式」？**
   这是两个正交维度：数据来源（asr / multimodal）决定查哪个集合；检索模式（dense/bm25/hybrid/hybrid_rerank）决定怎么查。混成一个参数会导致「想换来源却被迫换模式」。代码里 `resolve_data_source()` 与 `settings.rag_retrieval_mode` 完全独立。

5. **多模态索引不存在时怎么办？**
   明确返回 `index_unavailable` / `course_not_indexed`，既不调用 Embedding，也不静默回落到 ASR 集合。静默回落会让用户以为看到了画面证据，实际没有，属于伪造能力。

6. **怎么保证引用不是编的？**
   `Evidence` 由检索结果生成，带 `chunk_id`、`source`、`start_time/end_time`；回答里只认 `[资料N]`，提取后再校验编号范围、课程归属和文本非空，越界或跨课程一律剔除（`extract_citations` + `audit_node`）。

7. **资料不足时怎么处理？**
   检索为空时不调用 LLM，直接返回「资料不足」；Agent 里用证据覆盖率（任务关键词被证据文本覆盖的比例，阈值 0.25）判断，不足先补充检索最多 2 轮，仍不足则拒答。

**数据与入库**

8. **切片粒度怎么定？**
   `chunk_size=500`、`overlap=50`，按课程分组合并，跨课程不混切（`_course_changed`）。融合后从 24 片变 41 片，我在报告里明确写「粒度变化本身会影响指标，不能把差异全归因 OCR」。

9. **OCR 覆盖率怎么表述才不算夸大？**
   只覆盖 410–500 秒，首尾有效帧跨度 55 秒，占全片 5.41%。这是「时间跨度」，不是「连续画面覆盖率」；没有 OCR 的区间一律标成纯 ASR，不做外推。

10. **重复入库怎么防？**
    入库前按 `course_id` 查已有主键，已存在就拒绝，不删不覆盖；多模态主键由 `multimodal_chunk_id(course_id, index)` 确定性生成，重复 dry-run 能识别已存在数据。

11. **ASR 和 OCR 怎么时间对齐？**
    以原始 ASR 片段为锚点分组窗口（默认 30 秒、停顿 5 秒断点），OCR 帧按真实时间戳落进窗口；同一帧不会被无控制地重复分配，窗口内重复画面文本去重，纯 OCR 窗口单独保留（`build_windows` / `_assign_ocr_frames` / `_ocr_only_window`）。

**Agent**

12. **为什么用 LangGraph 而不是一条链？**
    需要「验证-补充检索」的分支与循环，以及可持久化的状态（thread_id）。六节点各自职责单一，`route_after_verify` 决定回补还是继续，链式结构表达不了。

13. **怎么防止 Agent 无限调用工具？**
    三层：业务层工具预算（≤8 次，执行前 `acquire()` 拦截）、框架层 `ToolCallLimitMiddleware` / `ModelCallLimitMiddleware`（模型 ≤6 次）、图执行 `recursion_limit` 兜底。超限返回明确状态，不静默截断。

14. **模型能不能自己换课程？**
    不能。`build_course_tools(course_id, ...)` 在构建时就把课程 ID 和 mode 绑死，工具参数里根本没有 `course_id`；MCP 侧同理，课程 ID 是服务端启动参数。

15. **Skills 和 Tools 的区别？**
    Tool 是可执行函数，有副作用（查 Milvus/MySQL）；Skill 是任务模板与约束文件，不执行代码，只规定步骤、输出格式与证据要求。技能必须显式加载，不做自动路由。

**工程与排障**

16. **预算怎么做到「发送前拦截 + 失败也计数」？**
    包装 httpx/requests 的 `send`：发送前判断类别额度，超了直接抛 `BudgetExceeded`；发出后无论成功失败都记账，SDK 内部重试同样走 `send`，所以绕不过去（P2.1 起沿用）。

17. **DeepAgents 为什么标成实验性？**
    两轮真实任务都没产出带引用的完整报告：P5.1 子智能体模型调用先用尽（partial），P5.2 触发图递归上限（failed）。发现了真实问题（SubAgent 不继承父 middleware、递归步数被中间件钩子吃掉、异常时状态丢失），但没在真实链路复验，所以不接入默认入口。

18. **一次真实的 bug？**
    `EvidenceCollector` 实现了 `__len__`，空账本布尔值为假，`collector = collector or EvidenceCollector()` 会把调用方传入的空账本替换掉，导致「检索到了但证据是空的」。改成显式 `is None` 判断。这是 pytest 抓出来的。

19. **MCP 层怎么防信息泄露？**
    异常只回 `RuntimeError: 内部错误，请查看服务端日志`，完整堆栈进服务端日志；工具白名单只有 4 个只读工具，不含 SQL/文件/Shell/写库。

20. **怎么保证测试不烧钱？**
    默认全部离线：检索用 FakeService，LLM 用 scripted model，数据库用 SQLite 内存库，Milvus 不连；真实付费验收单独写脚本，带 HTTP 请求硬预算（如 LLM 16 / Embedding 8 / Rerank 8），失败请求也计数。

## 5. 真实技术难点与取舍（12 个）

1. **Milvus 版本兼容**：pymilvus 3.0.4 对服务端 2.5.4，需要确认 ARRAY、VARCHAR 主键、BM25 Function 是否可用。先查真实版本再定 Schema，避免「本地能建、服务端报错」。
2. **融合切片导致指标不可比**：24 → 41 片，切片变了，指标必然变。取舍是不做第三个控制组（会多花 Embedding 预算），而是在报告里把归因限制写清楚。
3. **OCR 只覆盖 55 秒**：不伪造覆盖率，只报「首尾有效帧跨度」，纯 ASR 区间保持原样。
4. **预算被 SDK 重试绕过**：在 `send` 层计数，而不是在业务函数里计数。
5. **SubAgent 不继承父 middleware**：框架默认行为，显式给 SubAgent 挂预算中间件，否则它是无限制通道。
6. **框架会自动补一个默认 SubAgent**：显式声明同名 `general-purpose` 覆盖它，保证全流程只有 2 个 Agent。
7. **recursion_limit 被中间件钩子吃掉**：一次模型调用占多步，40 步在 6 次模型调用后就会误触发；调到 100 并改流式快照回收。
8. **异常时已产出内容丢失**：`invoke` 抛错拿不到状态，改 `stream(stream_mode="values")` 逐帧保存，失败时回收最后快照。
9. **空账本被 `or` 替换**：`__len__` 引发真值陷阱，改 `is None`。
10. **引用编号有效 ≠ 语义正确**：审计只能做结构性校验（编号、课程、非空），语义支持度必须人工核对——P5.2 报告里明确写了这一项没达成。
11. **MCP 异常泄露连接串**：错误信息原样返回会把内网 IP、密码带出去，改为只回异常类型。
12. **FastMCP 生成 Schema 的限制**：`**kwargs` 无法建模参数，改成显式签名后，客户端传 `course_id` 会被 JSON Schema 直接丢弃，课程范围仍然安全。

## 6. 核心源码阅读顺序

1. `src/studylens/settings.py`、`paths.py` —— 先看配置与路径，知道有哪些开关。
2. `src/studylens/db/models.py` + `src/studylens/api/courses.py` —— 课程与任务的数据模型、上传入口。
3. `src/studylens/pipeline.py::process_video` —— 写路径主流程（转录 → 入库）。
4. `src/studylens/rag/chunker.py` + `fusion.py` —— 切片与多模态融合。
5. `src/studylens/rag/retrieval_service.py` → `retriever.py` → `hybrid_retriever.py` —— 检索四模式与来源选择。
6. `src/studylens/evidence.py` —— Evidence/Citation 与引用提取（理解「召回 ≠ 引用」）。
7. `src/studylens/api/qa.py` + `rag/qa.py` —— 问答链路。
8. `src/studylens/agent/nodes.py` + `graph.py` —— 六节点 Agent 与状态流转。
9. `src/studylens/agent/tools.py` —— 工具绑定与预算拦截。
10. `src/studylens/agent/skills.py` + `skills/*/SKILL.md` —— 技能加载。
11. `src/studylens/mcp/catalog.py` → `server.py` → `client.py` —— MCP 白名单与协议适配。
12. `src/studylens/agent/deep_agent.py`（选读，实验性）。

## 7. 简历项目描述

**精简版（2 行）**

> StudyLens-AI：课程视频 RAG 学习平台（FastAPI + Milvus + LangGraph + Vue3）。实现 ASR/OCR 多模态融合入库与四模式检索，回答带可跳转的视频时间戳引用；12 题评估集上 Hybrid+Rerank Recall@5 0.85。

**详细版（4 条 bullet）**

> - 设计并实现课程视频知识库：FFmpeg + faster-whisper 转录、关键帧 OCR、按时间窗融合 ASR 与画面文本，切片后写入 Milvus（ASR 集合与多模态集合分离，重复入库防护）。
> - 实现 dense / BM25 / hybrid / hybrid_rerank 四模式检索，数据来源与检索模式解耦；多模态索引缺失时显式报错不回落；构建 12 题人工标注评估集，Hybrid+Rerank Recall@5 0.85、证据命中率 1.0。
> - 基于 LangGraph 实现规划-检索-验证-补充-写作-引用审计 Agent，工具层绑定课程范围并做调用预算（工具/模型/时长），引用越界与跨课程引用自动剔除。
> - 实现 3 个可加载学习技能与只读 MCP Server（FastMCP stdio，4 个工具，参数校验 + 课程绑定），532 个后端测试全离线通过，Ruff 与前端构建通过。

## 8. 术语读法

| 术语 | 近似读法 | 含义 |
| --- | --- | --- |
| RAG | 阿尔-诶-记 / ræɡ | Retrieval-Augmented Generation，检索增强生成 |
| Embedding | 因-贝丁 / ɪmˈbedɪŋ | 文本转向量 |
| Reranker | 瑞-兰克儿 / riːˈræŋkər | 重排模型，对候选重新打分 |
| RRF | 阿尔-阿尔-艾弗 | Reciprocal Rank Fusion，倒数排名融合 |
| BM25 | 比-艾姆-二五 | 经典关键词打分算法 |
| ASR | 诶-艾斯-阿尔 | 自动语音识别 |
| OCR | 欧-西-阿尔 | 光学字符识别 |
| Chunk | 春克 / tʃʌŋk | 文本切片 |
| Recall@5 | 瑞-考-艾特-五 | 前 5 条里召回了多少相关项 |
| Precision@5 | 普瑞-西-韧-艾特-五 | 前 5 条里有多少是相关的 |
| MRR | 艾姆-阿尔-阿尔 | 平均倒数排名，衡量正确项排多前 |
| Agent | 诶-真特 / ˈeɪdʒənt | 能规划并调用工具的智能体 |
| MCP | 艾姆-西-匹 | Model Context Protocol，模型上下文协议 |
| stdio | 斯坦达德-艾欧 | 标准输入输出，MCP 的一种本地传输方式 |
| Tool | 兔儿 / tuːl | 可执行函数 |
| Skill | 斯-ki-欧 | 任务模板与约束，不执行代码 |
| Citation | 赛-特-神 / saɪˈteɪʃn | 引用 |
| Budget | 巴-ject / ˈbʌdʒɪt | 调用预算上限 |
| Fallback | 佛-奥-拜克 | 降级/回落（本项目明确禁止静默回落） |
