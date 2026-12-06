"""initial courses and processing_tasks

Revision ID: 0001
Revises:
Create Date: 2026-12-05

手写初始迁移，与 src/studylens/db/models.py 中的模型保持一致。
执行命令：python -m alembic upgrade head
"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "courses",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("course_id", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("video_path", sa.String(length=512), nullable=False),
        sa.Column("video_duration", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        mysql_charset="utf8mb4",
    )
    # 模型中 unique=True + index=True 对应唯一索引
    op.create_index(
        "ix_courses_course_id", "courses", ["course_id"], unique=True
    )
    op.create_index("ix_courses_status", "courses", ["status"])

    op.create_table(
        "processing_tasks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("course_id", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("stage", sa.String(length=50), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=True),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["course_id"], ["courses.id"]),
        sa.PrimaryKeyConstraint("id"),
        mysql_charset="utf8mb4",
    )
    op.create_index(
        "ix_processing_tasks_course_id",
        "processing_tasks",
        ["course_id"],
    )
    op.create_index(
        "ix_processing_tasks_status", "processing_tasks", ["status"]
    )


def downgrade():
    op.drop_index("ix_processing_tasks_status", table_name="processing_tasks")
    op.drop_index("ix_processing_tasks_course_id", table_name="processing_tasks")
    op.drop_table("processing_tasks")

    op.drop_index("ix_courses_status", table_name="courses")
    op.drop_index("ix_courses_course_id", table_name="courses")
    op.drop_table("courses")
