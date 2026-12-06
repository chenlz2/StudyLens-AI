"""
双库同步失败的简易台账

用途：当旧 Collection 写入成功、新 Collection 写入或校验失败时，
把失败信息记录到本地 JSON 文件，便于人工/脚本按 course_id 修复。

设计取舍：
- 只是本地文件台账，不是分布式事务，也不保证多进程并发安全；
- 只记录“待修复”，不删除任何已写入的数据；
- repair 脚本修复成功后调用 clear_failure 清除记录。
"""
import json
from datetime import datetime, timezone
from pathlib import Path

# 默认台账路径（相对项目根目录执行）
DEFAULT_LEDGER_PATH = Path("data") / "sync" / "pending_sync.json"


def _resolve(path):
    return Path(path) if path is not None else DEFAULT_LEDGER_PATH


def load_ledger(path=None):
    """读取台账，文件不存在或损坏时返回空字典。"""
    ledger_path = _resolve(path)
    if not ledger_path.is_file():
        return {}

    try:
        with open(ledger_path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save(ledger, path=None):
    ledger_path = _resolve(path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)


def record_failure(course_id, message, detail=None, path=None):
    """记录一次同步失败；同一课程重复失败会覆盖为最新一次。"""
    ledger = load_ledger(path)
    ledger[course_id] = {
        "course_id": course_id,
        "message": message,
        "detail": detail or {},
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    _save(ledger, path)
    return ledger[course_id]


def clear_failure(course_id, path=None):
    """修复成功后清除该课程的失败记录。"""
    ledger = load_ledger(path)
    if course_id in ledger:
        ledger.pop(course_id)
        _save(ledger, path)
        return True
    return False


def list_failures(path=None):
    """列出所有待修复的课程。"""
    return sorted(load_ledger(path).values(), key=lambda item: item["course_id"])
