# StudyLens-AI

基于课程视频转录、向量检索与 RAG 问答的本地智能学习平台。

## 项目简介

StudyLens-AI 面向技术课程学习场景，将课程视频处理为带时间轴的结构化转录与向量知识库，并提供课程管理、后台处理状态跟踪、视频播放和基于课程资料的问答能力。问答结果保留真实检索来源及起止时间，前端可点击来源跳转到视频对应位置，便于核对答案依据。

当前版本为 **V1**，核心链路已经打通：上传视频 → 提取音频 → Whisper 转录 → 文档切片与向量化 → Milvus 入库 → 课程检索问答 → 来源时间戳定位。

## V1 已实现功能

### 课程与视频

- 课程列表分页、课程详情查询和课程重命名。
- 上传常见格式课程视频，显示真实文件传输进度。
- 上传后返回 `202`，由 FastAPI `BackgroundTasks` 执行后台处理。
- 视频流式播放与 HTTP Range 请求，支持拖动进度条。
- 上传路径校验、扩展名与大小校验，以及登记失败后的临时文件清理。

### 视频处理与知识入库

- FFprobe 提取视频元数据，FFmpeg 提取音频。
- faster-whisper 本地语音识别，生成带片段起止时间的 JSON/TXT 转录。
- 转录缓存与配置指纹校验，有效缓存可复用。
- 转录文档加载、相邻片段合并与文本切片。
- 批量 Embedding、Milvus Collection 创建及课程向量入库。
- 入库前按 `course_id` 检查已有数据，已存在时拒绝重复入库，不覆盖或删除原数据。
- Pipeline 状态文件记录真实阶段、耗时、缓存复用、错误与入库统计。

### 任务与状态

- MySQL 持久化课程及处理任务，任务状态包括 `pending`、`running`、`completed`、`failed`、`partial`。
- 单进程默认最多一个重型视频处理任务，任务通过原子条件更新认领，避免重复执行。
- 课程任务列表与任务详情接口，前端任务中心和上传页自动轮询。
- 失败阶段及经过清理的错误信息可查询；异常不会向客户端暴露内部堆栈或密钥。

### RAG 学习工作台

- 问题向量化后，限定 `course_id` 进行 Top-K 向量检索。
- 检索为空时直接返回“资料不足”，不调用 LLM。
- 使用课程片段构建上下文，通过 LangChain LCEL 调用聊天模型生成回答。
- 返回真实检索来源、文本、分数、课程 ID 与起止时间，不由模型编造时间戳。
- Vue 学习工作台采用左侧视频、右侧问答布局；支持提问、停止请求、切换课程、来源跳转。
- Markdown 回答经 DOMPurify 清洗后渲染，降低 XSS 风险；Milvus INT64 ID 按字符串传到前端，避免 JavaScript 精度丢失。

### Windows 本地启动

- 双击 `start.bat` 自动检查 MySQL、Milvus 隧道、FastAPI 和 Vue 前端。
- 健康的服务自动跳过，端口被其他程序占用时只报告，不结束进程。
- 服务在独立 PowerShell 窗口运行，全部就绪后自动打开浏览器。

## 技术栈

| 层次 | 实际使用技术 |
|---|---|
| 后端 | Python 3.11、FastAPI、Uvicorn、Pydantic |
| 数据持久化 | MySQL、SQLAlchemy 2、Alembic |
| 视频与音频 | FFprobe、FFmpeg |
| 语音识别 | faster-whisper（本地 Whisper 模型，可使用 CPU/CUDA） |
| 文档处理 | LangChain Document、文本切片器 |
| 向量与问答 | OpenAI 兼容 Embedding/Chat API、LangChain Core、LCEL |
| 向量数据库 | Milvus、PyMilvus，通过本地 SSH 隧道访问 |
| 前端 | Vue 3、TypeScript、Vite、Vue Router、Element Plus、Axios |
| 前端内容安全 | markdown-it、DOMPurify |
| 自动化验证 | pytest、Python unittest、Mock、SQLite 内存库、vue-tsc、Vite build |

## 架构与数据流

```text
Vue 3 前端（5173）
  ├─ 课程中心 / 上传页 / 任务中心 / 学习工作台
  └─ Axios → Vite Proxy（/api、/health）
                 ↓
FastAPI 后端（127.0.0.1:8000）
  ├─ 课程、上传、视频、任务、问答 API
  ├─ BackgroundTasks → 任务认领与状态落库
  └─ 视频处理 Pipeline
       ├─ FFprobe / FFmpeg
       ├─ faster-whisper → 带时间轴转录
       ├─ Document 加载与切片
       ├─ Embedding API
       └─ Milvus 入库
                 ↓
RAG 问答：问题 → Embedding → 按课程检索 Milvus
        → 构建上下文 → Chat LLM → 回答 + 真实来源时间戳

MySQL：课程元数据、处理任务、状态与错误
本地 data/：上传视频、音频、转录、缓存和 Pipeline 状态（不纳入 Git）
Milvus：课程 Chunk 向量、文本及来源时间轴元数据
```

## 项目结构

```text
Studylens-AI/
├─ src/studylens/          # FastAPI、Pipeline、RAG、ASR、数据库与配置
│  ├─ api/                 # 课程、问答、任务路由及请求/响应模型
│  ├─ asr/                 # Whisper 模型管理与转录
│  ├─ db/                  # SQLAlchemy 模型与会话
│  ├─ media/               # 视频元数据与音频提取
│  ├─ rag/                 # 加载、切片、Embedding、Milvus、检索与问答
│  ├─ main.py              # FastAPI 应用入口
│  ├─ pipeline.py          # 视频到知识库的处理编排
│  └─ tasks.py             # 后台任务认领、执行与结果落库
├─ frontend/               # Vue 3 + TypeScript 单页应用
│  └─ src/
│     ├─ api/              # Axios 与后端接口封装
│     ├─ components/       # 课程卡片、状态标签、来源列表
│     ├─ layouts/          # 主布局
│     ├─ router/           # 页面路由
│     ├─ types/            # 与后端响应对应的 TypeScript 类型
│     ├─ utils/            # 格式化与安全 Markdown 渲染
│     └─ views/            # 四个核心页面
├─ alembic/                # 数据库迁移配置与初始迁移
├─ configs/                # 环境变量示例（不包含真实密钥）
├─ scripts/                # 启动、服务检查、隧道和已有课程导入脚本
├─ test/                   # 自动化测试及历史手动验证脚本
├─ data/                   # 本地视频与处理产物（按规则忽略，不提交）
├─ start.bat               # Windows 资源管理器一键启动入口
└─ alembic.ini             # Alembic 配置
```

## 启动方式

### 前置条件

- Windows 10/11，Windows PowerShell 5.1。
- 本地 MySQL 已启动并监听 `3306`，数据库结构已通过 Alembic 初始化。
- Milvus 服务可访问；当前部署方式需要 SSH 隧道，密码由用户手动输入。
- Conda 环境 `studylens` 可用。当前启动脚本使用 `E:\p\anda_\envs\studylens\python.exe`，其他机器需按实际解释器路径调整。
- Node.js 18+，前端依赖已安装。
- 已根据 `configs/.env.example` 准备本地 `.env`。真实 `.env`、密码、API Key 不纳入版本管理。
- 上传入库和 RAG 问答会分别调用真实 Embedding/Chat API，需自行配置合法额度；启动服务本身不会自动调用这些接口。

首次安装后端与前端依赖：

```powershell
# 后端（项目根目录，使用 studylens 环境对应的 Python）
python -m pip install -e ".[dev]"

# 前端
cd frontend
npm ci
```

### 一键启动（推荐）

在 Windows 文件资源管理器中双击项目根目录的 `start.bat`，脚本依次：

1. 检查 MySQL `3306`，未监听则报告并退出。
2. 检查 Milvus `19530` 的真实连接；未就绪时复用 `scripts/start_milvus_tunnel.ps1`，等待用户输入 SSH 密码并完成连接检查。
3. 检查 FastAPI `8000/health`，未就绪时启动 Uvicorn，不使用 `--reload`。
4. 检查 Vue `5173`，未就绪时执行 `npm run dev`。
5. 所有服务就绪后打开 <http://127.0.0.1:5173>。

也可以从项目根目录执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_dev.ps1
```

仅检查服务状态：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check_services.ps1
```

### 分别启动

先确保 MySQL、Milvus 隧道已就绪，再分别打开终端：

```powershell
# 后端，在项目根目录执行
E:\p\anda_\envs\studylens\python.exe -m uvicorn studylens.main:app --app-dir src --host 127.0.0.1 --port 8000

# 前端，在另一个终端执行
cd frontend
npm run dev
```

后端文档：<http://127.0.0.1:8000/docs>。修改 `.env` 后需要重启后端进程；关闭某个服务对应的终端窗口会停止该服务。

## 主要接口

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 轻量健康检查 |
| GET | `/api/courses` | 课程分页列表 |
| POST | `/api/courses/upload` | 上传视频并创建后台处理任务 |
| GET | `/api/courses/{course_id}` | 课程详情 |
| PATCH | `/api/courses/{course_id}` | 修改课程名称 |
| GET | `/api/courses/{course_id}/video` | 视频播放，支持 Range |
| GET | `/api/courses/{course_id}/tasks` | 课程任务列表 |
| GET | `/api/tasks/{task_id}` | 任务详情与失败信息 |
| POST | `/api/qa/ask` | 指定课程的 RAG 问答 |

## 自动化验证

前端：

```powershell
cd frontend
npm run typecheck
npm run build
```

后端安全测试使用 pytest、unittest、Mock、SQLite 内存库和临时目录，默认不访问真实 MySQL/Milvus，不调用付费 API，不处理真实视频：

```powershell
# 项目根目录执行；test/conftest.py 默认跳过手动与真实服务脚本
python -m pytest -q
```

需要运行全部历史手动脚本时，显式开启：

```powershell
$env:STUDYLENS_RUN_HEAVY_TESTS="1"
python -m pytest -q
```

V1 验收执行的测试文件为：

- `test/db/test_db.py`
- `test/pipeline/test_pipeline.py`
- `test/api/test_courses_api.py`
- `test/api/test_upload_tasks.py`
- `test/api/test_qa_api.py`
- `test/rag/test_retriever.py`
- `test/rag/test_qa.py`
- `test/rag/test_vector_management.py`

`test/` 中还保留了早期手动验证脚本。部分脚本会在导入时加载 Whisper、调用真实 Embedding/LLM、连接或写入 Milvus，**默认已由 `test/conftest.py` 排除，不属于自动化测试范围**。

代码风格检查：

```powershell
python -m ruff check src test
```

CI 配置位于 `.github/workflows/ci.yml`，会执行 ruff 与安全测试。

## 当前限制与后续优化

- 当前是本地单用户 V1，未实现登录鉴权、权限隔离和公网部署。
- 失败任务重试接口与前端按钮尚未实现；服务重启后的中断任务需要人工核查，不自动恢复。
- 面向用户的课程删除功能尚未实现。底层虽有 Milvus 单课程删除辅助函数，但尚未形成 MySQL、Milvus 与本地文件一致性保障的完整删除流程。
- 当前处理链为音频转录驱动，尚未实现 OCR、关键帧多模态理解、学习笔记/面试题生成或 LangGraph Agent。
- RAG 为单课程 Top-K 向量检索，尚未加入混合检索、Reranker 和引用级答案校验。
- 后台任务使用 FastAPI `BackgroundTasks` 和单进程串行执行，不包含独立任务队列、分布式调度或跨进程恢复。
- 入库重复检查是应用层预检查，不等同于多写入者场景下的事务性幂等保证。
- 启动脚本面向当前 Windows 开发机，Conda 路径固定；其他环境需要调整解释器与基础设施配置。
- 课程 4 的历史失败记录按验收要求保留，不在本次收尾中恢复或重跑。

## 开发原则

- 保留视频原始证据与真实时间戳，避免无依据的模型生成。
- 不在服务启动或模块导入时加载重型模型、调用付费 API、写入数据库或执行入库。
- 仅处理拥有合法使用权限的视频材料。
- 真实密钥、服务器敏感配置、视频、缓存、运行数据、依赖目录和构建产物不纳入 Git。

## 版本

v1.0.0
