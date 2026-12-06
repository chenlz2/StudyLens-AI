"""
核心业务表：courses 与 processing_tasks

状态取值统一约定为：
pending / running / completed / failed / partial
"""
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from studylens.db.session import Base

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_PARTIAL = "partial"


class Course(Base):
    """课程主表"""

    __tablename__ = "courses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 业务课程 ID（如 jsonloader_real_001），全局唯一
    course_id: Mapped[str] = mapped_column(
        String(128), unique=True, index=True
    )
    name: Mapped[str] = mapped_column(String(255))
    video_path: Mapped[str] = mapped_column(String(512))
    # 视频时长，单位秒；元数据缺失时允许为空
    video_duration: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), default=STATUS_PENDING, index=True
    )
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    tasks: Mapped[list["ProcessingTask"]] = relationship(
        back_populates="course"
    )


class ProcessingTask(Base):
    """课程处理任务表，记录每次流水线的执行情况"""

    __tablename__ = "processing_tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 关联 courses 主键（注意：这里是整型外键，不是业务 course_id 字符串）
    course_id: Mapped[int] = mapped_column(
        ForeignKey("courses.id"), index=True
    )
    status: Mapped[str] = mapped_column(
        String(20), default=STATUS_PENDING, index=True
    )
    # 当前处理阶段：metadata / audio / transcribe / ingest / done
    stage: Mapped[str | None] = mapped_column(String(50), nullable=True)
    # 失败原因，成功时为空
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    course: Mapped[Course] = relationship(back_populates="tasks")
