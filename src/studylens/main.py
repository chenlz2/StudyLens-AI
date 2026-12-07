"""
FastAPI 应用入口

只负责应用装配与路由注册：
- 不在启动时加载 Whisper 模型
- 不调用 Embedding/LLM API
- 不执行任何入库操作
"""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from studylens.api.courses import router as courses_router
from studylens.api.qa import router as qa_router
from studylens.api.qa_v2 import router as qa_v2_router
from studylens.api.tasks import router as tasks_router

APP_NAME = "StudyLens-AI API"
APP_VERSION = "0.1.0"

# 开发环境默认允许 Vite 本地前端访问，可用 CORS_ORIGINS 覆盖（逗号分隔）
DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


def _cors_origins():
    """从环境变量读取允许的前端来源列表"""
    raw = os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    return [item.strip() for item in raw.split(",") if item.strip()]


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="StudyLens-AI 课程检索与问答后端接口",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["system"], summary="健康检查")
def health():
    """轻量健康检查，不访问数据库或模型服务"""
    return {
        "status": "ok",
        "name": APP_NAME,
        "version": APP_VERSION,
    }


app.include_router(qa_router)
app.include_router(qa_v2_router)
app.include_router(courses_router)
app.include_router(tasks_router)
