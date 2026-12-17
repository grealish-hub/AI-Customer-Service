# AIhelper 电商智能客服

AIhelper 是一个基于 FastAPI 和 LangGraph 的电商客服项目。用户可以通过聊天页面咨询商品和政策、查询订单物流、申请售后。项目将知识检索、业务工具调用、会话记忆和运营评估接入同一套服务。

## 主要功能

- **知识问答**：从知识库检索相关内容，重排并检查证据，回答时附上引用。
- **订单与售后**：通过 MCP 调用物流和售后服务，退款及建工单等写操作需要用户确认。
- **多轮对话**：结合历史消息进行指代消解，使用摘要和滑动窗口控制模型上下文长度。
- **知识运营**：支持知识录入、从对话中挖掘问答、审核低置信问题和运行评估。
- **观测与分类**：通过 Langfuse 查看调用链和用量，支持主题分类器训练、评测和 ONNX 导出。

## 技术栈

| 技术 | 在项目中的用途 |
| --- | --- |
| Python 3.12、FastAPI、Uvicorn | 提供 HTTP API、静态页面和 SSE 流式聊天接口 |
| LangGraph | 用状态图组织意图分流、检索、工具调用和人工确认，保存图执行状态 |
| LangChain、langchain-openai | 封装兼容 OpenAI 接口的聊天模型、消息和工具调用 |
| SQLAlchemy、MySQL | 异步访问会话、消息、知识片段、工单和审核记录等业务数据 |
| Milvus | 存储知识向量及文本索引，提供向量、BM25 和混合检索 |
| MCP、LangChain MCP Adapters | 连接独立的物流与售后工具服务 |
| Langfuse | 在配置后记录模型与工具调用链、Token 用量和成本 |
| SQLite | 通过 LangGraph 的异步 checkpointer 持久化图状态 |
| Docker Compose、uv、pytest | 启动依赖服务、管理 Python 环境和运行测试 |

聊天、嵌入和重排使用独立的上游配置，可在 `.env` 中设置对应的 `CHAT_*`、`EMBED_*`、`RERANK_*` 参数。模型服务需要支持项目使用的对应接口。

## 系统架构

```mermaid
flowchart TD
    UI[聊天与管理页面] --> API[FastAPI]
    API --> G[LangGraph 对话编排]
    G --> LLM[聊天模型]
    G --> R[知识检索]
    R --> E[嵌入与重排服务]
    R --> V[(Milvus)]
    G --> T[统一工具执行引擎]
    T --> B[内置工具]
    T --> M[MCP 物流与售后服务]
    API --> DB[(MySQL)]
    G --> DB
    G --> C[(SQLite 检查点)]
    G -. 调用链 .-> F[Langfuse]
```

### 对话流程

聊天接口 `POST /api/chat` 通过 SSE 返回回答增量、工具事件、引用和会话 ID。前端收到需要用户确认的事件时展示确认界面。

1. **恢复上下文**：读取会话摘要和最近消息，进行指代消解，例如将“那这单呢”补全为可供后续处理的问题。
2. **识别意图**：将问题分为商品咨询、退款退货、售后、物流、订单、投诉、人工、闲聊和其他九类，再映射到对应路径。
3. **按路径处理**：商品咨询先检索知识并检查证据；退款和售后先查询订单与政策；投诉、闲聊等可走固定回复；订单、物流和人工服务进入 Agent。
4. **执行工具**：Agent 根据上下文选择工具，工具结果回传模型，直到生成最终回答或达到步数上限。写操作经过用户确认，工具执行过程记录审计日志。
5. **保存结果**：记录会话消息和图状态，按条件触发历史摘要，并在配置 Langfuse 时记录调用链。

对话图定义在 `app/graph/build.py`，节点在 `nodes.py`，分流规则在 `routing.py`，状态字段在 `state.py`。运行和流式输出由 `runtime.py` 管理。

### 知识库与 RAG

知识文档经过分段和切块后写入 MySQL，再向量化并同步到 Milvus。知识片段保留章节路径等信息，供回答引用和审核使用。

检索链路先标准化问题并扩展关键词，再使用稠密向量和 BM25 混合召回。Milvus 使用 RRF 合并两路结果，随后调用重排服务筛选候选。检索后结合最高分、有效证据数、分差和关键条款命中情况计算置信度，并进行语义充分性检查。证据不足时进入兜底路径，证据充足时将编号证据交给模型生成回答。

相关实现位于 `app/kb/` 和 `app/core/retrieval.py`、`confidence.py`、`selfcheck.py`。低置信问题和用户反馈可进入审核与知识补充流程。

### 工具与数据

`app/tools/registry.py` 汇总内置和 MCP 工具，`engine.py` 统一处理参数校验、权限、超时、只读工具重试和审计。写操作需要确认，超时后不会自动重试。物流和售后 MCP 服务分别位于 `mcp_servers/`。

MySQL 保存业务数据及运营记录，Milvus 保存检索索引，SQLite 保存 LangGraph 检查点。会话摘要和最近消息共同构成模型上下文，具体逻辑见 `app/core/memory.py` 和 `summarizer.py`。

## 本地启动

需要 Python 3.12、uv、Docker Compose 和 Make。先复制配置文件，填写模型服务地址、模型名和密钥。

```bash
cp -n .env.example .env
uv sync
make dev
```

启动脚本会拉起 MySQL、Milvus 及其依赖和两个 MCP 服务，然后启动应用。打开 [聊天页面](http://localhost:8000) 或 [管理后台](http://localhost:8000/admin)。API 文档位于 [http://localhost:8000/docs](http://localhost:8000/docs)。

首次使用知识问答时，按需构建知识库并向量化。已有数据的环境先确认建库脚本的行为。

```bash
make kb-build
make kb-vectorize
```

## 目录与常用命令

| 位置 | 内容 |
| --- | --- |
| `app/api/`、`app/static/` | HTTP 接口与聊天、管理页面 |
| `app/graph/` | 对话状态、节点、分流及运行时 |
| `app/core/` | 模型客户端、检索、记忆、置信度和观测 |
| `app/kb/` | 文档切块、入库、向量同步和问答挖掘 |
| `app/tools/`、`mcp_servers/` | 工具注册执行与业务 MCP 服务 |
| `app/db/`、`sql/` | 数据模型、仓储和数据库初始化脚本 |
| `scripts/`、`tests/` | 离线评估、训练、运维脚本与测试 |

`make help` 查看带说明的命令，`make test` 运行测试。Langfuse 可通过 `make langfuse-up` 单独启动，主题分类器训练和导出需要安装 `ml` 依赖组。更多部署信息见 [DEPLOY.md](DEPLOY.md)。
