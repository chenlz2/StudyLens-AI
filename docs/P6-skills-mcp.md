# P6 Skills 与 MCP 学习说明（面向 Python 初学者）

> 状态：P6.1 已安装 `mcp==1.30.0` / `langchain-mcp-adapters==0.3.2` 并完成真实协议验收
> （stdio 握手、工具发现、真实协议调用、参数与安全校验）；业务检索仍用 Mock，
> 未产生任何 LLM / Embedding / Reranker 请求。

本文件回答三件事：Skills 和 Tools 到底差在哪、MCP Server 和 Client 是什么关系、
以及这次新增的每个文件负责什么。

## 1. Skills 和 Tools 的区别

| | Tool（工具） | Skill（技能） |
| --- | --- | --- |
| 本质 | **可执行的函数**：有入参、有返回值 | **任务模板 + 约束**：只是一段被加载的说明 |
| 谁执行 | 框架调用 Python 代码 | 不执行代码，只改变模型的工作方式 |
| 例子 | `search_course_material(question)` | `interview-preparation`：先检索、再出 5 道题、每题必须带引用 |
| 会不会产生副作用 | 会（查 Milvus、查 MySQL） | 不会（只是提示词与步骤） |

一句话：**Tool 负责「取到数据」，Skill 负责「规定这类任务怎么做才算合格」**。
本项目里技能不能自己检索，它只是要求 Agent 去调用已有的只读工具。

判断标准：如果你写的东西需要被「执行」，它是 Tool；如果它是「要求模型按某种步骤与格式做事」，它是 Skill。

## 2. MCP Server 和 MCP Client 的关系

```
Client（调用方）  --stdio 管道-->  Server（提供方）
   langchain-mcp-adapters            studylens.mcp.server
   发起 tool 调用                    执行只读课程工具、返回 JSON
```

- Server 是**能力的提供方**：把 4 个只读课程工具按 MCP 协议注册出去；
- Client 是**能力的消费方**：连接 Server、拉取工具清单、发起调用；
- 两者可以是同一个进程里的两个对象，也可以是两个进程（本项目用 stdio 子进程）。

## 3. 为什么内部工具不必全部 MCP 化

MCP 的价值是**跨进程/跨应用复用**。本项目里：

- FastAPI、LangGraph Agent、DeepAgents 都在同一个进程，直接调用 Python 函数最快；
- 如果全部改成 MCP，每次检索都要多一次进程间序列化与管道通信，纯属额外开销；
- 所以 MCP Server 是**对外的适配层**（给外部 IDE、其他 Agent 用），
  内部主链路继续直接调用 `studylens.agent.tools`。

原则：**协议适配层只加在边界上，不加在内部调用链上。**

## 4. stdio 的通信方式

- Client 用 `subprocess` 启动 Server 命令（这里是 `python -m studylens.mcp.server --course-id xxx`）；
- 双方通过标准输入/标准输出交换 **按行分割的 JSON-RPC 消息**；
- 标准错误（stderr）留给日志，不参与协议，所以 `print` 调试信息要写到 stderr；
- 进程退出即连接结束，不需要端口、不需要鉴权，适合本地单机。

## 5. 每个新增文件的职责

| 文件 | 职责 |
| --- | --- |
| `src/studylens/agent/skills.py` | 读取 `skills/*/SKILL.md`、按名称或关键词选技能、拼接证据约束 |
| `skills/course-summary/SKILL.md` | 课程知识点总结技能 |
| `skills/interview-preparation/SKILL.md` | 面试题与参考答案技能 |
| `skills/quiz-generation/SKILL.md` | 练习题生成技能 |
| `src/studylens/mcp/catalog.py` | 只读工具白名单 + 参数校验（不依赖 mcp SDK，可单测） |
| `src/studylens/mcp/server.py` | FastMCP stdio 服务端，把 catalog 注册成 MCP 工具 |
| `src/studylens/mcp/client.py` | MultiServerMCPClient 最小示例：发现工具 → 调用 → 打印 |
| `test/agent/test_skills.py` | 技能加载/选择/注入与 API 行为测试 |
| `test/mcp/test_mcp_catalog.py` | 白名单、参数校验、课程绑定、只读限制测试 |
| `test/mcp/test_mcp_protocol.py` | 真实协议测试（未装依赖时跳过） |

## 6. 完整调用流程

```mermaid
flowchart TD
    A[用户: 给我 5 道面试题] --> B[POST /api/v2/agent/run skill=interview-preparation]
    B --> C[skills.resolve_skill 读取 SKILL.md]
    C --> D[apply_skill: 技能步骤 + 证据约束 + 用户任务]
    D --> E[LangGraph Agent 规划/检索/验证/生成]
    E --> F[search_course_material 返回真实课程证据]
    F --> G[回答 + [资料N] 引用]
    G --> H[audit: 只保留可核验引用]
```

MCP 分支（对外）：

```mermaid
flowchart LR
    A[外部客户端] -->|stdio JSON-RPC| B[studylens.mcp.server]
    B --> C[catalog.call_course_tool]
    C --> D[agent/tools.py 只读业务函数]
    D --> E[RetrievalService / MySQL 只读]
```

## 7. 最小 MCP Server 与 Client 学习示例

```python
# server.py —— 只做协议适配
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo")


@mcp.tool()
def add(a: int, b: int) -> int:
    """两数相加"""
    return a + b


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

```python
# client.py —— 发现工具并调用
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient({
    "demo": {"command": "python", "args": ["server.py"], "transport": "stdio"}
})


async def main():
    tools = await client.get_tools()          # 发现工具
    print([t.name for t in tools])            # ['add']
    print(await tools[0].ainvoke({"a": 1, "b": 2}))  # 3


asyncio.run(main())
```

本项目只是把 `add` 换成 4 个只读课程工具，并额外做了参数校验与课程绑定。

## 8. 5 道常见面试题

**1）Skills 和 Tools 的本质区别是什么？**
Tool 是可执行的函数，负责取数据、有副作用；Skill 是任务模板与约束，本身不执行，
只规定「这类任务必须怎么做、必须引用什么、不允许做什么」。

**2）为什么课程 ID 不能放在 MCP 工具参数里？**
参数就是模型或客户端能控制的东西。把 `course_id` 放进参数，等于把「能访问哪些数据」交给调用方，
会越权检索其他课程。正确做法是服务端启动时绑定课程 ID。

**3）为什么内部调用不全部改成 MCP？**
MCP 解决跨进程/跨应用复用；同进程内直接调用 Python 函数没有序列化与管道开销。
在边界加适配层、内部保持直连，才是合理的分层。

**4）stdio 传输有什么特征？**
Client 拉起 Server 子进程，通过 stdin/stdout 传输按行分割的 JSON-RPC 消息，stderr 留给日志；
无需端口与鉴权，适合同机集成，但不能跨机器。

**5）如何保证技能不会「凭模型先验编造课程知识」？**
技能正文只写步骤与输出要求，检索必须通过只读工具完成；
最终回答再用引用审计（`[资料N]` 必须对应真实证据）过滤，编号无效或跨课程的引用会被剔除。
