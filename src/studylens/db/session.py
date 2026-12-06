"""
MySQL 数据库连接与会话管理

- SQLAlchemy 2.x 同步 Engine，PyMySQL 驱动
- 连接参数全部来自环境变量（.env 由 config 模块负责加载）
- 模块导入时只创建 Engine 对象，不会建立连接，更不会写入数据库
"""
import os
from collections.abc import Iterator

from sqlalchemy import URL, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

# 复用 config 模块的 .env 加载逻辑，避免重复实现
from studylens import config  # noqa: F401


class Base(DeclarativeBase):
    """所有 ORM 模型的声明基类"""


def build_database_url() -> URL:
    """
    用 URL.create 构建连接地址。

    密码中的 @ # / : 等特殊字符会被正确转义，
    不会像手写字符串那样导致连接失败。
    """
    return URL.create(
        drivername="mysql+pymysql",
        username=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        database=os.getenv("MYSQL_DATABASE", "studylens"),
        query={"charset": "utf8mb4"},
    )


# pool_pre_ping：取用连接前先探活，自动剔除失效连接
# pool_recycle：连接定期重建，需小于 MySQL wait_timeout
engine = create_engine(
    build_database_url(),
    pool_pre_ping=True,
    pool_recycle=1800,
    pool_size=5,
    max_overflow=10,
    echo=False,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


def get_db() -> Iterator[Session]:
    """
    FastAPI 依赖：每个请求一个 Session。

    事务提交由具体业务代码显式执行；
    这里负责异常回滚和最终的连接释放。
    """
    db = SessionLocal()
    try:
        yield db
    except Exception:
        # 业务异常时回滚未提交的修改
        db.rollback()
        raise
    finally:
        db.close()
