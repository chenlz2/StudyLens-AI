"""
课程管理接口

- 列表（分页）、详情、修改课程名称、处理任务查询
- 视频上传（202 受理 + 后台处理）与视频播放（支持 Range）
- 暂不实现删除，避免 MySQL、Milvus 与本地文件之间出现数据不一致
"""
import logging
import mimetypes
import re
from typing import List, Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from studylens.api.schemas import (
    CourseListResponse,
    CourseResponse,
    CourseUpdateRequest,
    TaskResponse,
    UploadResponse,
)
from studylens.api.uploads import (
    cleanup_course_dir,
    new_course_id,
    resolve_authorized_video,
    safe_display_name,
    save_upload_file,
)
from studylens.db.models import (
    STATUS_PENDING,
    STATUS_RUNNING,
    Course,
    ProcessingTask,
)
from studylens.db.session import get_db
from studylens.media.metadata import get_video_metadata
from studylens.tasks import max_active_tasks, run_processing_task

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/courses", tags=["courses"])


def _get_course_or_404(course_id: str, db: Session) -> Course:
    """按业务课程 ID 查询，不存在时返回 404"""
    course = db.scalar(
        select(Course).where(Course.course_id == course_id)
    )
    if course is None:
        raise HTTPException(status_code=404, detail="课程不存在")
    return course


@router.get("", response_model=CourseListResponse, summary="课程列表")
def list_courses(
    page: int = Query(1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
    db: Session = Depends(get_db),
):
    total = db.scalar(select(func.count()).select_from(Course))
    items = db.scalars(
        select(Course)
        .order_by(Course.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()

    return CourseListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{course_id}", response_model=CourseResponse, summary="课程详情")
def get_course(course_id: str, db: Session = Depends(get_db)):
    return _get_course_or_404(course_id, db)


@router.patch("/{course_id}", response_model=CourseResponse, summary="修改课程信息")
def update_course(
    course_id: str,
    payload: CourseUpdateRequest,
    db: Session = Depends(get_db),
):
    course = _get_course_or_404(course_id, db)

    course.name = payload.name
    # 显式提交事务；异常时由 get_db 统一回滚
    db.commit()
    db.refresh(course)

    return course


@router.get(
    "/{course_id}/tasks",
    response_model=List[TaskResponse],
    summary="课程处理任务列表",
)
def list_course_tasks(course_id: str, db: Session = Depends(get_db)):
    course = _get_course_or_404(course_id, db)

    tasks = db.scalars(
        select(ProcessingTask)
        .where(ProcessingTask.course_id == course.id)
        .order_by(ProcessingTask.id.desc())
    ).all()

    return tasks


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=202,
    summary="上传视频并创建后台处理任务",
)
def upload_course(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    name: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    """
    上传受理流程：
    队列检查 → 分块落盘 → 视频解析校验 → 同一事务创建课程与 pending 任务
    → 事务提交成功后登记后台任务 → 返回 202。
    """

    # ① 限制等待中的任务数量，避免队列无限堆积
    active = db.scalar(
        select(func.count())
        .select_from(ProcessingTask)
        .where(ProcessingTask.status.in_([STATUS_PENDING, STATUS_RUNNING]))
    )
    if active >= max_active_tasks():
        raise HTTPException(status_code=429, detail="处理队列已满，请稍后上传")

    # ② 服务端生成 course_id 与安全文件名，分块保存
    course_id = new_course_id()
    course_dir, video_path, _size = save_upload_file(file, course_id)

    # ③ 用现有 ffprobe 能力验证视频真实可解析
    try:
        metadata = get_video_metadata(video_path)
    except Exception:
        cleanup_course_dir(course_dir)
        raise HTTPException(
            status_code=400,
            detail="视频解析失败，请上传有效的视频文件",
        )

    if not metadata.get("has_audio"):
        cleanup_course_dir(course_dir)
        raise HTTPException(
            status_code=400,
            detail="视频不包含音轨，无法进行语音识别",
        )

    # ④ 同一事务中创建课程与 pending 任务
    course_name = (name or "").strip()[:255] or safe_display_name(
        file.filename, course_id
    )
    course = Course(
        course_id=course_id,
        name=course_name,
        video_path=str(video_path),
        video_duration=metadata.get("duration"),
        status=STATUS_PENDING,
        chunk_count=0,
    )
    task = ProcessingTask(course=course, status=STATUS_PENDING)

    try:
        db.add(course)
        db.add(task)
        db.commit()
        db.refresh(task)
    except Exception:
        db.rollback()
        # ⑤ 失败补偿：数据库未登记成功时清理已保存的文件
        cleanup_course_dir(course_dir)
        logger.exception("课程登记失败，已尝试清理上传文件：%s", course_id)
        raise HTTPException(status_code=500, detail="课程登记失败，请稍后重试")

    # ⑥ 事务提交成功后才登记后台任务，只传标识，不传 Session/ORM 对象
    background_tasks.add_task(run_processing_task, task.id, course_id)

    return UploadResponse(
        course_id=course_id,
        task_id=task.id,
        status=STATUS_PENDING,
    )


@router.get("/{course_id}/video", summary="课程视频播放（支持 Range）")
def get_course_video(
    course_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    """按数据库记录定位视频，仅允许授权目录内的文件"""
    course = _get_course_or_404(course_id, db)
    path = resolve_authorized_video(course.video_path)
    return _build_video_response(path, request)


def _iter_file(path, start=0, length=None, chunk_size=1024 * 1024):
    """分块读取文件；指定 length 时只发送 Range 请求的字节区间"""
    remaining = length
    with open(path, "rb") as f:
        f.seek(start)
        while True:
            if remaining is not None:
                if remaining <= 0:
                    break
                chunk = f.read(min(chunk_size, remaining))
            else:
                chunk = f.read(chunk_size)
            if not chunk:
                break
            if remaining is not None:
                remaining -= len(chunk)
            yield chunk


def _build_video_response(path, request):
    """构造视频响应：无 Range 返回 200 全量，单段 Range 返回 206"""
    size = path.stat().st_size
    media_type = (
        mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    )
    headers = {"Accept-Ranges": "bytes"}
    range_header = request.headers.get("range")

    # 仅支持单段 bytes Range；多段或非法格式按 RFC 允许的方式忽略
    match = (
        re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
        if range_header
        else None
    )

    if match and (match.group(1) or match.group(2)):
        start_s, end_s = match.groups()
        if not start_s:
            # 后缀范围：bytes=-N 表示最后 N 字节
            start = max(size - int(end_s), 0)
            end = size - 1
        else:
            start = int(start_s)
            end = min(int(end_s), size - 1) if end_s else size - 1

        if start > end or start >= size:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{size}"},
            )

        length = end - start + 1
        return StreamingResponse(
            _iter_file(path, start, length),
            status_code=206,
            media_type=media_type,
            headers={
                **headers,
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Content-Length": str(length),
            },
        )

    return StreamingResponse(
        _iter_file(path),
        media_type=media_type,
        headers={**headers, "Content-Length": str(size)},
    )
