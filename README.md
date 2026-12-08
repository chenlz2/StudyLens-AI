# StudyLens-AI

把一门技术课程视频，变成**可检索、可引用、可跳转**的知识库，并在其上做 RAG 问答与学习任务 Agent。

面向技术课程学习场景：上传视频 → 转录/关键帧/OCR → 切片与向量化 → 多路检索 → 回答带真实证据与视频时间戳。

> 说明：本项目是个人作品，真实跑通过全链路（含付费 Embedding/Reranker/LLM 调用），但不做公网部署、无登录鉴权。文中所有指标均来自本仓库内真实执行记录，未实现的写在「已知局限」。

## 1. 项目背景与核心功能

看视频学技术有三个痛点：**找不回原话**、**不知道答案出处在第几分钟**、**笔记和面试题要自己整理**。StudyLens-AI 的做法是：

1. 把视频拆成带时间轴的文本证据（ASR 语音 + 关键帧 OCR 画面文字）；
2. 用向量/关键词/混合检索把证据找出来，答案必须带 `[资料N]` 引用和起止秒数；
3. 在前端点击来源直接跳到视频对应位置，人工核对。

已实现的核心功能：

| 模块 | 能力 |
| --- | --- |
| 课程与任务 | 上传视频、后台任务、任务状态（pending/running/completed/failed/partial）、课程列表/详情/重命名、视频 Range 播放 |
| 内容处理 | FFprobe/FFmpeg 抽音频、faster-whisper 转录、关键帧采样与去重、远程 RapidOCR 识别、ASR+OCR 时间对齐融合（多模态部分为离线脚本流程） |
| 知识入库 | 切片、批量 Embedding、Milvus 入库、重复入库防护、ASR 集合与多模态集合分离 |
| 检索 | dense / bm25 / hybrid / hybrid_rerank 四种模式，数据来源 asr / multimodal 两个维度独立选择 |
| 问答 | 限定课程的 RAG 问答、证据列表、引用审计、时间戳、资料不足时拒答 |
| Agent | LangGraph 规划-执行-验证-补充-写作-审计，调用预算与工具限制 |
| Skills | course-summary / interview-preparation / quiz-generation 三个技能，显式加载 |
| MCP | FastMCP stdio Server + MultiServerMCPClient 示例，只暴露 4 个只读课程工具 |
| 实验性 | DeepAgents 复杂学习任务（`/api/v2/agent/deep`），未达验收标准，不进入正式入口 |

## 2. 技术栈与选型原因

| 层 | 选型 | 为什么 |
| --- | --- | --- |
| 后端 | Python 3.11 + FastAPI + Pydantic | 同步阻塞的视频/检索任务放线程池，接口自文档化，类型校验前置 |
| 关系库 | MySQL + SQLAlchemy 2 + Alembic | 课程/任务状态需要事务与条件更新（任务认领靠 `UPDATE ... WHERE status=pending`） |
| 向量库 | Milvus 2.5.4 + pymilvus 3.0.4 | 原生支持 dense + sparse(BM25 Function)、RRF 与按课程过滤，避免自己拼混合检索 |
| ASR | faster-whisper（本地） | 不上传音频，无按分钟计费；转录用配置指纹缓存 |
| OCR | 远程 RapidOCR（HTTP，SSH 隧道） | 本机没有 GPU/依赖重，OCR 放独立服务；对无 OCR 环境可整段跳过 |
| 文档/LLM | LangChain LangGraph + OpenAI 兼容 Embedding/Chat | 需要可控的多步流程与工具调用，而不是一条 LCEL 链 |
| 前端 | Vue 3 + TypeScript + Vite + Element Plus | 类型与后端 Schema 对齐，构建快，适合单页工作台 |
| 测试 | pytest + unittest + Mock + SQLite 内存库 | 默认不碰真实 MySQL/Milvus/付费 API，保证可离线回归 |
| MCP | mcp 1.30.0 + langchain-mcp-adapters 0.3.2 | 官方 SDK，stdio 本地传输，便于被外部 Agent 复用 |

## 3. 实际完成的业务流程

### 3.1 视频到知识库（写路径）

**上传后的后台任务（默认路径，只做 ASR）**

```text
上传(multipart) → 落盘 + 建任务(202) → 后台任务认领
  → FFprobe 元数据 / FFmpeg 抽音频
  → faster-whisper 转录（带片段起止时间，缓存复用）
  → 合并/切片 → 批量 Embedding → Milvus ASR 集合
  → pipeline 状态文件 + 任务状态落库
```

**多模态索引（离线脚本，尚未接入上传后台任务）**

```text
scripts/run_video_ocr.py            关键帧采样 + 远程 OCR（可选，需 OCR_SERVICE_URL）
scripts/fuse_learning_context.py    ASR+OCR 时间对齐 → LearningContext → 切片
scripts/ingest_multimodal_chunks.py dry-run 优先 → 批量 Embedding → 多模态集合
```

> 现状说明：多模态链路已真实跑通（41 个切片入库、A/B/C/D 四组评估完成），但它是**独立的离线脚本流程**，上传视频后不会自动生成多模态索引。多模态索引缺失时，检索返回 `index_unavailable`，不会静默回落到 ASR 集合。

### 3.2 问答（读路径）

```text
问题 → 判断数据来源(asr/multimodal) → 对应集合就绪检查
  → 按模式检索(dense/bm25/hybrid/hybrid_rerank) → 按 course_id 过滤
  → 候选重排（可选）→ 组装 Evidence（含来源/起止时间/模态/帧）
  → 构建上下文 → Chat LLM → 回答中的 [资料N]
  → 引用审计（编号越界/跨课程一律剔除）→ 返回 citations
  → 前端点击来源跳转视频时间点（多模态还带帧时间戳）
```

## 4. 项目目录结构

```text
Studylens-AI/
├─ src/studylens/
│  ├─ api/            # courses/uploads/tasks/qa/agent 路由与 schemas
│  ├─ agent/          # LangGraph Agent(tools/state/graph/nodes)、Skills、DeepAgents(实验)
│  ├─ asr/            # Whisper 模型管理与转录
│  ├─ db/             # SQLAlchemy 模型与会话
│  ├─ media/          # 视频元数据、音频、关键帧
│  ├─ ocr/            # 远程 OCR 客户端与批处理
│  ├─ rag/            # 加载/切片/融合/Embedding/Milvus/混合检索/问答/预算
│  ├─ mcp/            # MCP catalog(白名单+校验) / server / client
│  ├─ evaluation/     # 检索评估指标与评估集
│  ├─ pipeline.py     # 视频→知识库编排
│  └─ main.py         # FastAPI 入口
├─ skills/            # 三个 SKILL.md（技能是约束文件，不是可执行代码）
├─ frontend/          # Vue 3 + TS 单页应用（课程中心/上传/任务/学习工作台）
├─ scripts/           # 启动、隧道、导入、多模态入库与评估、真实验收脚本
├─ docs/              # P5/P6 技术设计与实现说明
├─ test/              # 离线安全测试（默认不触真实服务）
├─ data/              # 视频/音频/转录/OCR缓存/评估结果（gitignore）
└─ configs/.env.example
```

## 5. 环境配置与启动

前置：Windows + PowerShell 5.1、Python 3.11、Node 18+、MySQL 3306、Milvus（默认通过 SSH 隧道访问 `127.0.0.1:19530`）。
下文的 `python` 指你本机的虚拟环境解释器（如 `python`、`py -3.11` 或某个 conda 环境中的 python）。

```powershell
# 依赖
python -m pip install -e ".[dev]"
cd frontend; npm ci

# 配置：复制 configs/.env.example 为 .env，填入 MySQL / Milvus / Embedding / Chat / (可选)OCR
# 真实密钥不纳入版本管理

# 后端
python -m uvicorn studylens.main:app --app-dir src --host 127.0.0.1 --port 8000

# 前端
cd frontend; npm run dev        # http://127.0.0.1:5173

# 一键（含 MySQL/Milvus 隧道/前后端检查）
双击 start.bat
```

> Milvus 隧道：`scripts/start_milvus_tunnel.ps1` 不包含任何服务器地址。请通过环境变量
> `MILVUS_TUNNEL_HOST` / `MILVUS_TUNNEL_USER`，或本地文件 `scripts/.milvus_tunnel.local.ps1`（已 gitignore）配置；
> 密码由 ssh 交互输入，不入库。

主要接口：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| GET/PATCH | `/api/courses`、`/api/courses/{id}` | 课程列表/详情/重命名 |
| POST | `/api/courses/upload` | 上传视频并建任务（202） |
| GET | `/api/courses/{id}/video` | 视频播放（Range） |
| GET | `/api/courses/{id}/tasks`、`/api/tasks/{id}` | 任务列表/详情 |
| POST | `/api/qa/ask` | RAG 问答（`data_source`、`mode` 可选） |
| GET | `/api/v2/agent/skills` | 可用学习技能 |
| POST | `/api/v2/agent/run` | LangGraph Agent 学习任务（可带 `skill`） |
| POST | `/api/v2/agent/deep` | DeepAgents 任务（**实验性**） |

## 6. 架构图

### 6.1 系统整体架构

```mermaid
flowchart TB
    subgraph FE["前端 Vue3 + TS (5173)"]
        V1[课程中心]
        V2[上传页]
        V3[任务中心]
        V4[学习工作台]
    end

    subgraph BE["FastAPI 后端 (8000)"]
        A1[courses / uploads / tasks API]
        A2[qa API]
        A3[agent API /api/v2/agent]
        P1[Pipeline 编排（ASR 路径）]
        P2[后台任务认领]
    end

    subgraph CORE["业务能力层"]
        R1[RetrievalService]
        R2[hybrid_retriever / reranker]
        R3[qa 上下文构建 + 引用审计]
        R4[Agent 工具层 tools.py]
        R5[Skills 加载器]
        R6[MCP catalog/server]
    end

    subgraph INFRA["基础设施"]
        M1[(MySQL 课程/任务)]
        M2[(Milvus: ASR 集合)]
        M3[(Milvus: 多模态集合)]
        S1[FFmpeg/FFprobe]
        S2[faster-whisper 本地]
        S3[RapidOCR 远程服务]
        S4[Embedding / Reranker / LLM API]
        S5[多模态离线脚本<br/>OCR / 融合 / 入库]
    end

    FE -->|Axios + Vite Proxy| BE
    A1 --> P2 --> P1
    P1 --> S1
    P1 --> S2
    P1 --> S4
    P1 --> M2
    S5 --> S3
    S5 --> S4
    S5 --> M3
    A1 --> M1
    A2 --> R1
    A3 --> R4 --> R1
    A3 --> R5
    R1 --> R2 --> M2
    R2 --> M3
    R2 --> S4
    A2 --> R3
    R6 --> R4
```

### 6.2 RAG 数据流与检索流程

```mermaid
flowchart LR
    subgraph UPLOAD["写路径 A：上传后台任务（只做 ASR）"]
        U1[ASR JSON 片段] --> U2[切片 chunk]
        U2 --> U3[批量 Embedding]
        U3 --> U4[(Milvus ASR 集合)]
    end

    subgraph OFFLINE["写路径 B：多模态离线脚本（不随上传自动触发）"]
        I1[ASR JSON 片段] --> I3[时间对齐融合]
        I2[OCR 帧 JSON] --> I3
        I3 --> I4[LearningContext]
        I4 --> I5[LangChain Document]
        I5 --> I6[切片 chunk]
        I6 --> I7[批量 Embedding]
        I7 --> I8[(Milvus 多模态集合)]
    end

    subgraph QUERY["读路径（在线）"]
        Q1[问题] --> Q2{data_source}
        Q2 -->|asr| Q3[ASR 集合]
        Q2 -->|multimodal| Q4{索引状态?}
        Q4 -->|index_unavailable| Q9[明确报错，不回落]
        Q4 -->|ok| Q5[多模态集合]
        Q3 --> Q6{检索模式}
        Q5 --> Q6
        Q6 -->|dense / bm25 单路| Q10[Top-5 Evidence]
        Q6 -->|hybrid| Q7[RRF k=60 融合]
        Q6 -->|hybrid_rerank| Q7
        Q7 --> Q8[重排 Reranker]
        Q7 -->|仅 hybrid，不重排| Q10
        Q8 --> Q10
        Q10 --> Q11[上下文 + LLM]
        Q11 --> Q12[引用审计 [资料N]]
        Q12 --> Q13[回答 + 时间戳/模态/帧]
    end
```

### 6.3 LangGraph Agent 执行流程

```mermaid
flowchart TD
    A[POST /api/v2/agent/run + 可选 skill] --> B[skills.resolve_skill 读取 SKILL.md]
    B --> C[apply_skill: 技能步骤 + 证据约束]
    C --> D[planner: 结构化 TaskPlan]
    D --> E[executor: 只读课程工具检索\n预算: 工具≤8 / 模型≤6]
    E --> F[verifier: 证据覆盖率校验]
    F -->|不足且轮次<2| G[supplement: 补充检索]
    G --> F
    F -->|足够| H[writer: 生成回答 + [资料N]]
    F -->|仍不足| I[拒答: 资料不足, 不调用 LLM]
    H --> J[audit: 引用越界/跨课程剔除]
    J --> K[status: completed / partial / insufficient\ncitation_status: cited / no_citation / insufficient]
    I --> K
```

## 7. 真实检索评估结果

来自 P4.1 真实入库（多模态集合 41 个切片）与 12 道评估题的四组对比（同一问题向量复用，Top-5，候选 10，RRF k=60）：

| 组 | 数据来源 | 检索模式 | Recall@5 | Precision@5 | MRR | 证据命中率 |
| --- | --- | --- | --- | --- | --- | --- |
| A | ASR | Dense | 0.50 | 0.36 | 0.5667 | 0.80 |
| B | ASR+OCR | Dense | 0.6417 | 0.24 | 0.6233 | 0.90 |
| C | ASR | Hybrid Rerank | 0.85 | 0.52 | 0.80 | 1.00 |
| D | ASR+OCR | Hybrid Rerank | 0.7583 | 0.32 | 0.85 | 0.90 |

可回答题数量：A/C 为 5 题（ASR 集合里 5 题有标注证据），B/D 为 10 题；无答案题不计入平均值。
真实请求消耗：入库 Embedding 5 次、查询 Embedding 21 次（成功 19）、Reranker 31 次（成功 24）、LLM 0 次。

结论与**限制**（如实记录）：

- 混合检索 + 重排（C/D）明显优于纯向量（A/B）；画面依赖题 mm02–mm06 在含 OCR 的集合上证据命中 **4/5**（mm03 失败）。
- 该实验是「整体融合方案对比」：ASR-only 24 切片、融合后 41 切片，**切片粒度本身变了**，不能把全部差异归因于 OCR。
- OCR 只覆盖 410–500 秒（首尾有效帧跨度 55 秒，占全片 5.41%），不代表连续画面覆盖率。
- 样本仅 12 题（6 画面相关/4 普通/2 无答案），属于小样本工程验证，不代表泛化性能。
- 评估题与「相关 chunk 映射」是在 AI 辅助下依据真实 ASR/OCR 原文构造的，逐题可人工核验；**没有做双人独立复核**，因此不应表述为严格意义上的人工标注基准。
- 本轮只评估检索层（Recall/Precision/MRR/证据命中），**没有** LLM 参与的答案质量或幻觉率评估。

## 8. 演示说明（无截图环境下的复现路径）

1. `start.bat` 启动 → 打开 <http://127.0.0.1:5173>；
2. 上传页选一个课程视频，观察任务中心从 `pending → running → completed`，上传进度只代表传输进度；
3. 课程中心进入学习工作台：左侧视频、右侧提问；提问后回答带 `[资料N]`，点击来源跳转到对应秒数；
4. 用接口验证检索模式与数据来源（**前端暂未提供切换入口**）：`POST /api/qa/ask` 传 `"mode":"hybrid_rerank"`、`"data_source":"multimodal"`，来源会带帧时间戳；若该课程没有多模态索引，返回 `index_unavailable`；
5. Agent 入口（后端 Swagger `POST /api/v2/agent/run`，带 `skill=interview-preparation`）返回规划、证据、引用与预算统计；
6. MCP：`python -m studylens.mcp.client --course-id <id> --question "..."` 打印工具清单与检索结果。

> 截图位：`docs/images/` 目前为空，交付时建议补「学习工作台」「任务中心」「Swagger Agent 调用」三张图。

## 9. 自动化验证

```powershell
# 后端（默认不触真实 MySQL/Milvus/付费 API）
python -m pytest -q
python -m ruff check src test

# 前端
cd frontend; npm run typecheck; npm run build
```

当前结果：后端 **532 passed / 90 subtests**，ruff **All checks passed**（详见交付报告）。

## 10. 已知局限与未来扩展

**已知局限（真实存在，未实现）**

1. 本地单用户、无登录鉴权、无公网部署；CORS 仅放行本地前端。
2. 前端只接了课程/上传/任务/问答；**检索模式切换、数据来源切换、Agent / Skills / MCP 入口、多模态索引状态**均只有后端接口，需要通过 Swagger 或 curl 演示。
3. 多模态索引由离线脚本构建，**未接入上传后台任务**；OCR 依赖远程服务与 SSH 隧道，覆盖范围取决于采样策略（本项目验证课程只覆盖 410–500 秒）。
4. 任务使用 `BackgroundTasks` 单进程串行，无队列/断点续跑/自动重试；服务重启后中断任务需人工核查。
5. 无课程删除闭环（MySQL/Milvus/本地文件一致性未做）；失败任务重试接口未实现。
6. DeepAgents 两轮真实任务（partial / failed）均未产出带引用的完整报告，标记为实验性，不进入正式入口。
7. Skills 选择只有「显式指定 + 关键词命中」，未用真实 LLM 验证输出合规性。
8. 检索评估为 12 题小样本，无 LLM 参与的答案质量/幻觉率评估。
9. 引用审计是**结构性校验**（编号范围、课程归属、文本非空），**不保证引用在语义上真正支持该结论**，语义正确性仍需人工核对。
10. Agent 的 `thread_id` 使用进程内 Checkpointer（MemorySaver），**不跨服务重启持久化**，重启后会话状态丢失。
11. 预算分两层，不是同一个计数器：业务侧是工具调用/模型调用/图步数上限（Middleware + 业务预算对象）；真实验收脚本另有一层 HTTP 请求硬预算（在 `httpx.send` 层发送前拦截，失败请求同样计数）。

**未来扩展（尚未开始，不在本次交付内）**

- Langfuse 可观测性、Redis 缓存、消息队列、任务队列与多实例部署；
- 课程删除与重建索引的一致性流程；
- 多模态覆盖率提升（更密的帧采样与画面变化检测）；
- 评测集扩充到 50+ 题并加入答案级评估。

## 11. 开发原则

- 保留原始证据与真实时间戳，宁可「资料不足」也不让模型编造；
- 不在导入或启动时加载重型模型 / 调用付费 API / 写入数据库；
- 只读工具白名单，模型不能改课程范围；
- 真实密钥、视频、缓存、评估产物不进 Git；
- 只处理拥有合法使用权限的视频材料。

## 版本

v1.0.0（P0–P6：上传与 ASR 入库、RAG 问答与引用、多模态入库与检索评估、LangGraph Agent、Skills、MCP；DeepAgents 为实验性，不进入正式入口）
