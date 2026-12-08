"""
MCP 适配层（协议适配，不含检索业务）

- catalog：与 SDK 无关的工具清单与参数校验，可在没有 mcp 依赖时单测；
- server：FastMCP stdio 服务端，把 catalog 暴露成 MCP 工具；
- client：langchain-mcp-adapters 的最小客户端示例。

约束：只暴露只读课程工具；课程 ID 由服务端启动参数固定，客户端无法传 course_id。
"""
