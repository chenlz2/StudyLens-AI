"""
Alembic 运行环境

- 元数据来自 ORM 模型，保证迁移与模型一致
- 数据库连接地址由环境变量构建，不硬编码、不落地密码
"""
from alembic import context
from sqlalchemy import create_engine, pool

from studylens.db.session import Base, build_database_url
from studylens.db import models  # noqa: F401  # 导入模型，注册全部表到元数据

target_metadata = Base.metadata


def run_migrations_offline():
    """离线模式：只生成 SQL，不连接数据库"""
    context.configure(
        url=build_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    """在线模式：独立连接执行迁移，结束后立即释放"""
    connectable = create_engine(
        build_database_url(),
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        with context.begin_transaction():
            context.run_migrations()

    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
