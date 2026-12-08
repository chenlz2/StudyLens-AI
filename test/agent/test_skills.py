"""
学习技能（Skills）离线测试

覆盖：技能读取、字段完整性、关键词命中、提示词渲染、非法输入拒绝，
以及 API 层「技能列表」与「显式指定技能」的参数传递。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fastapi.testclient import TestClient

from studylens.agent.skills import (
    EVIDENCE_CONSTRAINTS,
    SkillError,
    apply_skill,
    list_skills,
    load_skill,
    match_skill,
    resolve_skill,
)
from studylens.main import app

EXPECTED = {"course-summary", "interview-preparation", "quiz-generation"}


class TestSkillLoading(unittest.TestCase):
    def test_all_three_skills_loaded(self):
        skills = list_skills()
        self.assertEqual({item.name for item in skills}, EXPECTED)

    def test_skill_fields_complete(self):
        for skill in list_skills():
            self.assertTrue(skill.description)
            self.assertTrue(skill.triggers)
            self.assertIn("执行步骤", skill.body)
            self.assertIn("输出要求", skill.body)
            self.assertIn("证据约束", skill.body)

    def test_render_prompt_contains_global_evidence_constraints(self):
        prompt = load_skill("course-summary").render_prompt()

        self.assertIn(EVIDENCE_CONSTRAINTS, prompt)
        self.assertIn("[资料N]", prompt)
        self.assertIn("（模型补充，非课程原文）", prompt)

    def test_unknown_skill_rejected(self):
        with self.assertRaises(SkillError):
            load_skill("no-such-skill")

    def test_path_traversal_rejected(self):
        for name in ("../secrets", "course summary", "", "A/B"):
            with self.assertRaises(SkillError):
                load_skill(name)


class TestSkillSelection(unittest.TestCase):
    def test_keyword_match(self):
        self.assertEqual(match_skill("帮我出几道练习题").name, "quiz-generation")
        self.assertEqual(match_skill("准备一下这节课的面试题").name, "interview-preparation")
        self.assertEqual(match_skill("梳理一下课程知识点提纲").name, "course-summary")

    def test_no_match_returns_none(self):
        self.assertIsNone(match_skill("今天天气怎么样"))

    def test_explicit_name_wins(self):
        skill = resolve_skill("quiz-generation", "帮我做课程总结")
        self.assertEqual(skill.name, "quiz-generation")

    def test_apply_skill_prepends_task(self):
        skill = load_skill("interview-preparation")
        text = apply_skill(skill, "给我 5 道面试题")

        self.assertTrue(text.startswith("# 学习技能：interview-preparation"))
        self.assertIn("用户任务：给我 5 道面试题", text)

    def test_apply_none_keeps_task(self):
        self.assertEqual(apply_skill(None, "原始任务"), "原始任务")


class TestSkillApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_list_skills_endpoint(self):
        response = self.client.get("/api/v2/agent/skills")

        self.assertEqual(response.status_code, 200)
        names = {item["name"] for item in response.json()}
        self.assertEqual(names, EXPECTED)

    @patch("studylens.api.agent.run_agent_task")
    def test_run_with_skill_injects_constraints(self, mock_run):
        mock_run.return_value = ("thread-1", {
            "course_id": "jsonloader_real_001",
            "mode": "dense",
            "answer": "报告正文 [资料1]",
            "citation_status": "cited",
            "status": "completed",
        })

        response = self.client.post("/api/v2/agent/run", json={
            "task": "给我 5 道面试题",
            "course_id": "jsonloader_real_001",
            "skill": "interview-preparation",
        })

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["skill"], "interview-preparation")
        # 响应里的 task 仍是用户原文，不暴露拼接后的长提示词
        self.assertEqual(body["task"], "给我 5 道面试题")

        enriched = mock_run.call_args[0][0]
        self.assertIn("# 学习技能：interview-preparation", enriched)
        self.assertIn("证据约束", enriched)
        self.assertIn("给我 5 道面试题", enriched)

    @patch("studylens.api.agent.run_agent_task")
    def test_unknown_skill_returns_400(self, mock_run):
        response = self.client.post("/api/v2/agent/run", json={
            "task": "任务",
            "course_id": "jsonloader_real_001",
            "skill": "no-such-skill",
        })

        self.assertEqual(response.status_code, 400)
        mock_run.assert_not_called()

    @patch("studylens.api.agent.run_agent_task")
    def test_without_skill_keeps_original_task(self, mock_run):
        mock_run.return_value = ("thread-2", {
            "course_id": "jsonloader_real_001",
            "mode": "dense",
            "answer": "回答 [资料1]",
            "citation_status": "cited",
            "status": "completed",
        })

        response = self.client.post("/api/v2/agent/run", json={
            "task": "解释一下 jq_schema",
            "course_id": "jsonloader_real_001",
        })

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["skill"])
        self.assertEqual(mock_run.call_args[0][0], "解释一下 jq_schema")


if __name__ == "__main__":
    unittest.main()
