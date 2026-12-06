"""
任务查询接口
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from studylens.api.schemas import TaskDetailResponse
from studylens.db.models import ProcessingTask
from studylens.db.session import get_db

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.get("/{task_id}", response_model=TaskDetailResponse, summary="任务详情")
def get_task(task_id: int, db: Session = Depends(get_db)):
    task = db.get(ProcessingTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    return TaskDetailResponse(
        id=task.id,
        course_id=task.course.course_id,
        status=task.status,
        stage=task.stage,
        error=task.error,
        created_at=task.created_at,
        started_at=task.started_at,
        finished_at=task.finished_at,
    )
