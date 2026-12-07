"""
Agent 验收预算保护（LLM / Embedding / Rerank）

设计要点：
1. 计数发生在「请求真正发出之前」，超限直接抛 BudgetExceeded，不会产生额外请求；
2. 补丁打在 openai 实际使用的 httpx2.Client.send 上（openai 3.x 已从 httpx 迁到 httpx2），
   同时覆盖 httpx 与 requests，涵盖 LLM、Embedding、Reranker 三类外呼；
3. SDK 内部重试会重复调用 send，因此"失败重试"同样计入预算；
4. `self-test` 用本地 Mock HTTP 服务离线验证：重试计数、超限不发送。

用法：
    python scripts/acceptance_agent_budget.py self-test
    python scripts/acceptance_agent_budget.py run        # 真实用例，需显式授权
"""
import argparse
import json
import os
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import httpx  # noqa: E402
import requests  # noqa: E402

try:
    import httpx2
except ImportError:  # pragma: no cover - 旧版 openai 走 httpx
    httpx2 = None

DEFAULT_LIMITS = {"llm": 12, "embedding": 12, "rerank": 4}


class BudgetExceeded(RuntimeError):
    """预算耗尽：在请求发出前抛出"""


class RequestBudget:
    """按类别统计并限制真实 HTTP 请求数"""

    def __init__(self, limits=None):
        self.limits = dict(DEFAULT_LIMITS)
        if limits:
            self.limits.update(limits)
        self.counters = defaultdict(int)
        self.records = []

    @staticmethod
    def classify(url):
        lowered = str(url).lower()
        if "/embeddings" in lowered:
            return "embedding"
        if "rerank" in lowered:
            return "rerank"
        if "/chat/completions" in lowered:
            return "llm"
        return "other"

    def before(self, category, url):
        if category not in self.limits:
            return
        if self.counters[category] + 1 > self.limits[category]:
            raise BudgetExceeded(
                f"{category} 请求已达上限 {self.limits[category]}，已阻止发送"
            )
        self.counters[category] += 1

    def after(self, category, url, status, elapsed_ms, usage):
        self.records.append({
            "category": category,
            "endpoint": str(url).split("?")[0],
            "status": status,
            "ms": round(elapsed_ms, 1),
            "usage": usage,
        })

    def snapshot(self):
        return {
            "limits": dict(self.limits),
            "counters": dict(self.counters),
            "total_ms": round(sum(item["ms"] for item in self.records), 1),
        }


def install(budget, extra_headers=None):
    """把预算拦截安装到所有实际使用的 HTTP 客户端入口"""

    original_httpx = httpx.Client.send
    original_httpx2 = httpx2.Client.send if httpx2 is not None else None
    original_requests = requests.sessions.Session.request

    def wrap_send(original, client_name):
        def send(self, request, **kwargs):
            category = budget.classify(request.url)
            budget.before(category, request.url)
            started = time.perf_counter()
            try:
                response = original(self, request, **kwargs)
            except Exception as exc:
                budget.after(category, request.url,
                             f"error:{type(exc).__name__}",
                             (time.perf_counter() - started) * 1000, None)
                raise

            usage = None
            try:
                usage = json.loads(response.read()).get("usage")
            except Exception:
                pass

            budget.after(category, request.url, response.status_code,
                         (time.perf_counter() - started) * 1000, usage)
            return response

        send.__name__ = f"budget_{client_name}_send"
        return send

    httpx.Client.send = wrap_send(original_httpx, "httpx")
    if original_httpx2 is not None:
        httpx2.Client.send = wrap_send(original_httpx2, "httpx2")

    def request(self, method, url, *args, **kwargs):
        category = budget.classify(url)
        budget.before(category, url)
        started = time.perf_counter()
        try:
            response = original_requests(self, method, url, *args, **kwargs)
        except Exception as exc:
            budget.after(category, url, f"error:{type(exc).__name__}",
                         (time.perf_counter() - started) * 1000, None)
            raise

        usage = None
        try:
            usage = response.json().get("usage")
        except Exception:
            pass

        budget.after(category, url, response.status_code,
                     (time.perf_counter() - started) * 1000, usage)
        return response

    requests.sessions.Session.request = request
    return budget


# ===== 离线自检 =====


class _MockHandler(BaseHTTPRequestHandler):
    calls = defaultdict(int)
    fail_times = defaultdict(int)

    def do_POST(self):
        path = self.path.split("?")[0]
        self.calls[path] += 1
        length = int(self.headers.get("content-length", "0"))
        self.rfile.read(length)

        if _MockHandler.fail_times.get(path, 0) > 0:
            _MockHandler.fail_times[path] -= 1
            body = b'{"error":{"message":"boom","type":"server_error"}}'
            self.send_response(500)
        elif path.endswith("/embeddings"):
            body = json.dumps({
                "object": "list",
                "data": [{"object": "embedding", "index": 0,
                          "embedding": [0.1] * 8}],
                "model": "mock",
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }).encode()
            self.send_response(200)
        else:
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0,
                "model": "mock",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                          "total_tokens": 5},
            }).encode()
            self.send_response(200)

        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def self_test():
    """离线验证：覆盖三类外呼、重试计数、超限不发送"""

    os.environ["no_proxy"] = "127.0.0.1,localhost"
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"

    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{port}/v1"

    budget = install(RequestBudget({"llm": 10, "embedding": 10, "rerank": 10}))

    import openai
    from langchain_openai import ChatOpenAI

    checks = []

    # 1) OpenAI SDK chat + embedding（对应 openai 3.x 的 httpx2 路径）
    client = openai.OpenAI(api_key="test", base_url=base_url, max_retries=0)
    client.chat.completions.create(
        model="mock", messages=[{"role": "user", "content": "hi"}]
    )
    client.embeddings.create(model="mock", input=["hi"])
    checks.append({
        "name": "openai chat+embedding counted",
        "pass": budget.counters["llm"] == 1 and budget.counters["embedding"] == 1,
    })

    # 2) LangChain ChatOpenAI（create_agent / writer / planner 使用）
    model = ChatOpenAI(api_key="test", base_url=base_url, model="mock",
                       max_retries=0)
    model.invoke("hello")
    checks.append({
        "name": "langchain ChatOpenAI counted",
        "pass": budget.counters["llm"] == 2,
    })

    # 3) SDK 重试计入预算：2 次失败 + 1 次成功 = 3 次真实请求
    _MockHandler.fail_times["/v1/chat/completions"] = 2
    before = budget.counters["llm"]
    retry_client = openai.OpenAI(api_key="test", base_url=base_url, max_retries=2)
    retry_client.chat.completions.create(
        model="mock", messages=[{"role": "user", "content": "retry"}]
    )
    checks.append({
        "name": "sdk retries counted",
        "pass": budget.counters["llm"] - before == 3,
    })

    # 4) requests 路径（Reranker 使用）
    budget.counters["rerank"] = 0
    requests.post(f"http://127.0.0.1:{port}/api/v1/services/rerank/text-rerank",
                  json={}, timeout=5)
    checks.append({
        "name": "requests rerank counted",
        "pass": budget.counters["rerank"] == 1,
    })

    # 5) 超限时在发送前拦截：服务端请求数不再增加
    budget.limits["llm"] = budget.counters["llm"]
    server_before = _MockHandler.calls["/v1/chat/completions"]
    blocked = False
    try:
        client.chat.completions.create(
            model="mock", messages=[{"role": "user", "content": "blocked"}]
        )
    except BudgetExceeded:
        blocked = True
    server_after = _MockHandler.calls["/v1/chat/completions"]
    checks.append({
        "name": "limit blocks before send",
        "pass": blocked and server_after == server_before,
    })

    # 6) 失败请求同样计数（预算不会被重试绕过）
    budget.limits["llm"] = 100
    _MockHandler.fail_times["/v1/chat/completions"] = 2
    before = budget.counters["llm"]
    try:
        fail_client = openai.OpenAI(api_key="test", base_url=base_url,
                                    max_retries=1)
        fail_client.chat.completions.create(
            model="mock", messages=[{"role": "user", "content": "x"}]
        )
    except Exception:
        pass
    checks.append({
        "name": "failed requests counted",
        "pass": budget.counters["llm"] - before == 2,
    })

    server.shutdown()
    print(json.dumps({
        "checks": checks,
        "snapshot": budget.snapshot(),
        "passed": all(item["pass"] for item in checks),
    }, ensure_ascii=False, indent=2))
    return 0 if all(item["pass"] for item in checks) else 1


# ===== 真实用例（需授权后执行）=====


def run_real_cases():
    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage

    from studylens.agent.graph import build_agent_graph
    from studylens.agent.nodes import default_agent_factory
    from studylens.main import app

    records = []

    def recording_factory(course_id, mode=None, on_event=None):
        """记录工具事件与模型请求的工具调用顺序"""

        events = []

        def emit(event):
            events.append(event)
            if on_event is not None:
                on_event(event)

        real_agent = default_agent_factory(course_id, mode=mode, on_event=emit)

        class RecordingAgent:
            def invoke(self, inputs, config=None):
                recorded = False
                try:
                    result = real_agent.invoke(inputs, config=config)
                    calls = []
                    for message in result.get("messages") or []:
                        if isinstance(message, AIMessage):
                            for call in (message.tool_calls or []):
                                calls.append({
                                    "name": call.get("name"),
                                    "args": call.get("args"),
                                })
                    records.append({
                        "course_id": course_id,
                        "mode": mode,
                        "tool_calls": calls,
                        "events": list(events),
                    })
                    recorded = True
                    return result
                finally:
                    if not recorded:
                        records.append({
                            "course_id": course_id,
                            "mode": mode,
                            "tool_calls": [],
                            "events": list(events),
                        })

        return RecordingAgent()

    graph = build_agent_graph(agent_factory=recording_factory)

    import studylens.api.agent as agent_api

    original = agent_api.run_agent_task
    agent_api.run_agent_task = lambda task, course_id, mode=None, thread_id=None: (
        original(task, course_id, mode=mode, thread_id=thread_id, graph=graph)
    )

    budget = install(RequestBudget())
    client = TestClient(app)
    course_id = os.getenv("ACCEPTANCE_COURSE_ID", "jsonloader_real_001")

    cases = [
        ("A", "总结这节课中 JSONLoader 的使用步骤，并给出每个步骤对应的视频时间段",
         "hybrid_rerank", "acc-p21-a"),
        ("B", "这节课有没有讲解 Kubernetes Pod 的调度策略？",
         "dense", "acc-p21-b"),
    ]

    results = []
    for name, task, mode, thread_id in cases:
        records.clear()
        started = time.perf_counter()
        response = client.post("/api/v2/agent/run", json={
            "task": task,
            "course_id": course_id,
            "mode": mode,
            "thread_id": thread_id,
        })
        results.append({
            "case": name,
            "http_status": response.status_code,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "response": response.json(),
            "agent_records": list(records),
        })
        if response.status_code != 200:
            break

    payload = {
        "budget": budget.snapshot(),
        "results": results,
        "requests": budget.records,
    }
    out_path = os.path.join(
        os.environ.get("TEMP", PROJECT_ROOT), "studylens_p21_run.json"
    )
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    for item in results:
        body = item["response"]
        print(
            f"case {item['case']}: http={item['http_status']} "
            f"status={body.get('status')} "
            f"answer={(body.get('answer') or '')[:60]} "
            f"tool_calls={body.get('tool_calls')} "
            f"exec={body.get('tool_executions')} "
            f"fail={body.get('tool_failures')} "
            f"blocked={body.get('tool_blocked')} "
            f"retries={body.get('retries')} "
            f"ms={item['elapsed_ms']}"
        )

    print(json.dumps(budget.snapshot(), ensure_ascii=False))
    print("detail:", out_path)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="self-test",
                        choices=["self-test", "run"])
    args = parser.parse_args()
    sys.exit(self_test() if args.mode == "self-test" else run_real_cases())
