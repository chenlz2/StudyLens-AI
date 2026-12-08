"""
学习技能（Skills）加载器

Skills 与 Tools 的区别：
- Tool 是模型可调用的「函数」，有参数和返回值，负责取数据；
- Skill 是「任务模板 + 证据约束」，本身不执行任何操作，
  只规定这类任务该怎么做、必须引用什么、不允许做什么。

实现方式（最小）：
- 每个技能是一个目录下的 SKILL.md，第一段是 front matter（name/description/triggers）；
- 不做自动发现框架、不做语义路由、不做技能进化；
- 选择方式只有两种：调用方显式指定 skill 名，或按关键词命中 triggers。
- 选中的技能正文会被拼接到任务提示词前面，作为系统级约束传递给现有 LangGraph Agent。

技能不复制任何检索实现，证据仍然由 search_course_material 等现有只读工具提供。
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from studylens.paths import PROJECT_ROOT

# 技能目录：项目根目录 skills/<skill-name>/SKILL.md
SKILLS_DIR = PROJECT_ROOT / "skills"

# 技能名只允许小写字母、数字、连字符，避免路径穿越
SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")

# 证据约束会追加到每个技能末尾，保证三个技能的行为一致
EVIDENCE_CONSTRAINTS = (
    "## 证据约束（强制）\n"
    "1. 课程知识必须来自 search_course_material / locate_video 返回的真实课程片段；\n"
    "2. 引用课程原文时写 [资料N]，N 是工具返回证据里的 rank 字段，只能引用真实存在的证据；\n"
    "3. 你自行补充的知识、代码示例必须标注「（模型补充，非课程原文）」，不得伪装成课程原文；\n"
    "4. 检索不到证据时直接说明资料不足，不要编造引用、时间戳或课程内容。"
)


class SkillError(ValueError):
    """技能不存在或格式非法"""


@dataclass(frozen=True)
class Skill:
    """一个已加载的学习技能"""

    name: str
    description: str
    triggers: tuple
    body: str
    path: Path

    def as_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "triggers": list(self.triggers),
        }

    def render_prompt(self):
        """把技能正文 + 统一证据约束渲染成提示词片段"""

        return f"# 学习技能：{self.name}\n{self.body.strip()}\n\n{EVIDENCE_CONSTRAINTS}"


def _parse_front_matter(text):
    """解析极简 front matter：--- 包裹的 key: value 行"""

    if not text.startswith("---"):
        return {}, text

    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text

    meta = {}
    for line in parts[1].strip().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip().lower()] = value.strip()

    return meta, parts[2].lstrip("\n")


def _parse_triggers(value):
    return tuple(
        item.strip() for item in (value or "").replace("，", ",").split(",")
        if item.strip()
    )


def load_skill(name):
    """
    读取单个技能。

    Raises:
        SkillError: 名称非法、技能不存在或缺少必填字段
    """

    if not name or not SKILL_NAME_PATTERN.match(str(name)):
        raise SkillError(f"非法的技能名：{name!r}")

    path = SKILLS_DIR / name / "SKILL.md"
    if not path.is_file():
        raise SkillError(f"技能不存在：{name}")

    meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
    if not meta.get("description"):
        raise SkillError(f"技能缺少 description：{name}")
    if not body.strip():
        raise SkillError(f"技能正文为空：{name}")

    return Skill(
        name=meta.get("name") or name,
        description=meta["description"],
        triggers=_parse_triggers(meta.get("triggers")),
        body=body,
        path=path,
    )


def list_skills():
    """列出全部合法技能，目录缺失时返回空列表"""

    if not SKILLS_DIR.is_dir():
        return []

    skills = []
    for directory in sorted(SKILLS_DIR.iterdir()):
        if not directory.is_dir() or not SKILL_NAME_PATTERN.match(directory.name):
            continue
        try:
            skills.append(load_skill(directory.name))
        except SkillError:
            # 单个技能格式错误不影响其他技能
            continue

    return skills


def match_skill(task):
    """
    按关键词命中技能（显式指定优先由调用方处理）。

    Returns:
        Skill 或 None
    """

    text = (task or "").lower()
    if not text:
        return None

    best = None
    best_hits = 0
    for skill in list_skills():
        hits = sum(1 for trigger in skill.triggers if trigger.lower() in text)
        if hits > best_hits:
            best, best_hits = skill, hits

    return best


def resolve_skill(name=None, task="", allow_match=True):
    """
    解析要使用的技能：显式名称优先，其次关键词命中。

    Returns:
        Skill 或 None（都不命中时返回 None，保持原有行为）
    """

    if name:
        return load_skill(name)
    if not allow_match:
        return None

    return match_skill(task)


def apply_skill(skill, task):
    """把技能要求拼到任务前面，作为本次任务的额外约束"""

    if skill is None:
        return task

    return f"{skill.render_prompt()}\n\n---\n\n用户任务：{task}"


def skill_hint(skill: Optional[Skill] = None):
    """给前端/调用方的可用技能提示"""

    if skill is not None:
        return skill.as_dict()
    return None
