"""
后台视频处理任务执行器（单进程 MVP）

设计要点：
- 原子认领：只有 pending 任务能被置为 running，杜绝同一任务重复执行
- 单进程内用一把锁串行执行重型任务，避免 Whisper 并发撑爆内存/显存
- 只接收 task_id / course_id 等标识，自行创建和关闭 Session，
  不持有请求级 Session 或 ORM 实例
"""
import logging
import re
import threading
from datetime import datetime

from sqlalchemy import select, update

from studylens.db.models import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PENDING,
    STATUS_RUNNING,
    Course,
    ProcessingTask,
)
from studylens.db.session import SessionLocal
from studylens.settings import current_settings

logger = logging.getLogger(__name__)

# 重型任务互斥锁：单进程内同时只跑一个视频处理任务
_heavy_lock = threading.Lock()


def max_active_tasks():
    """pending + running 任务数上限，防止等待队列无限增长（MAX_ACTIVE_TASKS）"""
    return current_settings().max_active_tasks


def sanitize_error(message, limit=500):
    """错误信息脱敏并截断，避免密钥等敏感内容入库或随接口返回"""
    text = str(message or "")
    text = re.sub(r"sk-[A-Za-z0-9._-]{6,}", "sk-***", text)
    return text[:limit]


def _set_task_stage(task_id, stage):
    """Pipeline 阶段回调：独立短事务更新阶段，写库失败不影响处理本身"""
    db = SessionLocal()
    try:
        db.execute(
            update(ProcessingTask)
            .where(ProcessingTask.id == task_id)
            .values(stage=stage)
        )
        db.commit()
    except Exception:
        db.rollback()
        logger.warning(
            "任务 %s 阶段写入失败：%s", task_id, stage, exc_info=True
        )
    finally:
        db.close()


def run_processing_task(task_id, course_id):
    """后台任务入口：由 FastAPI BackgroundTasks 调用"""

    # ① 原子认领：pending → running，重复调用时 rowcount=0 直接返回
    db = SessionLocal()
    try:
        claim = db.execute(
            update(ProcessingTask)
            .where(
                ProcessingTask.id == task_id,
                ProcessingTask.status == STATUS_PENDING,
            )
            .values(
                status=STATUS_RUNNING,
                stage="queued",
                started_at=datetime.utcnow(),
            )
        )
        if claim.rowcount != 1:
            db.rollback()
            logger.info("任务 %s 非 pending 状态，跳过重复执行", task_id)
            return

        db.execute(
            update(Course)
            .where(Course.course_id == course_id)
            .values(status=STATUS_RUNNING)
        )
        db.commit()

        video_path = db.scalar(
            select(Course.video_path).where(Course.course_id == course_id)
        )
    except Exception:
        db.rollback()
        logger.exception("任务 %s 启动时数据库操作失败", task_id)
        return
    finally:
        db.close()

    if not video_path:
        _finalize(task_id, course_id, {
            "status": "failed",
            "stage": "validate",
            "error": "课程记录不存在或缺少视频路径",
        })
        return

    # ② 串行执行重型任务；等待中的任务停留在 running/queued
    with _heavy_lock:
        try:
            # 延迟导入，避免 API 进程启动时加载 ASR 依赖
            from studylens.pipeline import process_video

            result = process_video(
                video_path,
                course_id=course_id,
                stage_callback=lambda stage: _set_task_stage(task_id, stage),
            )
        except Exception as exc:
            # process_video 自身已兜底，这里再防一层未预期异常
            result = {
                "status": "failed",
                "stage": "unknown",
                "error": f"{type(exc).__name__}: {exc}",
            }

        _finalize(task_id, course_id, result)


def _finalize(task_id, course_id, result):
    """根据真实 Pipeline 结果落库最终状态，不伪造成功"""
    pipeline_status = result.get("status")
    error = result.get("error") or result.get("warning")

    if pipeline_status == "completed":
        task_status = course_status = STATUS_COMPLETED
    elif pipeline_status == "partial":
        # 部分入库：明确标记 partial，不删除已有向量
        task_status = course_status = STATUS_PARTIAL
    elif pipeline_status == "skipped_existing":
        # 已入库不代表本次执行成功，保守标记 partial，提示人工核查
        task_status = course_status = STATUS_PARTIAL
        error = "Milvus 已存在该课程数据，本次未重新入库，请人工核查"
    else:
        task_status = course_status = STATUS_FAILED

    db = SessionLocal()
    try:
        db.execute(
            update(ProcessingTask)
            .where(ProcessingTask.id == task_id)
            .values(
                status=task_status,
                stage=result.get("stage") or "done",
                error=sanitize_error(error) if error else None,
                finished_at=datetime.utcnow(),
            )
        )

        course_values = {"status": course_status}
        if result.get("chunk_count") is not None:
            course_values["chunk_count"] = result["chunk_count"]
        db.execute(
            update(Course)
            .where(Course.course_id == course_id)
            .values(**course_values)
        )

        db.commit()
    except Exception:
        # 状态写库失败：回滚并保留现场（Pipeline 状态文件仍在），
        # 不自动重跑、不删除任何向量，等待人工核查
        db.rollback()
        logger.exception("任务 %s 最终状态写入失败，请人工核查", task_id)
    finally:
        db.close()
