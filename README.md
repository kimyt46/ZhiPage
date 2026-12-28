# 知页 ZhiPage

知页 ZhiPage 是基于 LangChain + FastAPI + Vue3 的 RAG 智能问答系统：支持知识库上传与多模态 PDF 解析、混合检索（向量 + BM25）+ 重排、带工具调用与思考过程流式展示的 Agent 问答。

## 功能

- **Agent 对话**：工具调用式 Agent，支持 RAG 检索、文档重排、时间/天气/用户信息等工具；SSE 流式推送「思考过程（检索 → HyDE → 重排 → 总结）」与逐字回答。
- **RAG 链路**：HyDE 生成假设性文档 → Chroma 向量检索 + 用户级 BM25 混合检索（按查询动态加权）→ CrossEncoder 重排（bge-reranker-v2-m3）→ 前 3 篇分批总结再综合。
- **知识库管理**：文件上传（SSE 进度）、MD5 去重、切片、文档列表/详情/切片查看、按文件名删除、清空；PDF 提取原始图片并按页展示。
- **多模态 PDF 解析**：PyMuPDF 提取内嵌图片；含图或文本过少的页面渲染后送视觉模型（DashScope/Ollama）生成页面描述；pHash 感知哈希去重；批量并发调用。
- **用户体系**：注册/登录（JWT）、Redis token 黑名单、用户信息 Redis 缓存、资料修改、头像上传。
- **会话管理**：MySQL 持久化会话与消息，首条消息自动生成会话标题。

## 技术栈

后端：FastAPI（异步）、SQLAlchemy 2 + aiomysql、Redis、ChromaDB、LangChain（Agent / Retriever / Prompt）、langchain-openai（聊天 / 嵌入 / 视觉统一走 OpenAI 兼容协议，可接百炼或 Ollama）、rank-bm25、sentence-transformers（CrossEncoder）、PyMuPDF、python-docx、python-pptx。
前端：Vue 3 + Vite + Pinia + Vue Router + Vant 4 + vue-i18n + marked / highlight.js / DOMPurify。

## 后端目录结构（精简后）

```
backend/
├── main.py                      # FastAPI 入口：中间件、路由、异常处理、startup/shutdown
└── app/
    ├── agent/
    │   ├── agent.py             # build_agent + SSE 流式输出（思考队列 + 逐字回答）
    │   └── agent_tools.py       # build_tools(user_id, thinking_callback) 闭包式工具集
    ├── core/
    │   ├── logger_handler.py    # 日志（控制台 + logs/agent_*.log）
    │   ├── success_response.py  # {code:200, message, data} 响应封装
    │   ├── failed_response.py   # 3 个全局异常处理器
    │   ├── failed_response_register.py
    │   └── rate_limit.py        # Redis 固定窗口限流依赖（RATE_LIMIT_ENABLED 开关）
    ├── db/
    │   ├── db_config.py         # 异步 MySQL 引擎 / 建表 / 连接检查
    │   └── redis_config.py      # Redis 客户端与缓存工具
    ├── models/                  # ChatSession / ChatMessage / User ORM
    ├── schemas/                 # Pydantic 请求/响应模型
    ├── services/
    │   └── session_store.py     # 会话历史读写（普通模块函数，无单例/代理）
    ├── router/
    │   ├── chat.py / chat_service.py
    │   ├── knowledge_router.py / knowledge_service.py   # 上传/查询/删除/图片
    │   ├── user.py              # 注册登录、资料、密码、token、头像 /file/*
    │   └── health.py
    ├── rag/
    │   ├── rag_service.py       # HyDE → 混合检索 → 重排 → 总结
    │   ├── vector_store.py      # VectorStoreService + get_vector_store() 单例
    │   ├── document_loader.py   # 按扩展名选择加载器
    │   ├── text_splitter.py     # RecursiveCharacterTextSplitter 封装
    │   ├── reorder_service.py   # CrossEncoder 懒加载与重排序
    │   ├── md5_manager/md5_store.py
    │   └── retrievers/          # empty_retriever / hybrid_retriever
    ├── config/                  # chroma.yaml / prompt.yaml
    ├── prompt/                  # main_prompt.txt / rag_summarize.txt
    └── utils/                   # factory(模型工厂) / file_handler / pdf_multimodal_loader /
                                 # vision_service / image_extractor / auth_utils / path_tool 等
```

## 启动

### 1. 后端

```bash
cd backend
cp .env.example .env        # 填写模型 API Key、MySQL、Redis、JWT 等配置
uv sync                     # 或 pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

依赖服务：MySQL（默认库 `chat_history`）、Redis（默认 `localhost:6379`，`.env` 中 `REDIS_HOST/PORT/DB` 生效）。启动时会自动建表、创建测试账号 `test / 666666`、检查重排序模型（缺失则从 ModelScope 下载到 `RERANKER_MODEL_PATH`）。

主要接口（完整见 `http://localhost:8000/docs`）：

| 模块 | 接口 |
|---|---|
| 聊天 | `POST /chat/agent/query/stream`（SSE）、`POST /chat/rag/query`、`GET/DELETE /chat/session/{id}`、`GET /chat/sessions/{user_id}` |
| 知识库 | `POST /knowledge/add/multiple/stream`（SSE）、`GET /knowledge/list`、`GET /knowledge/detail`、`GET /knowledge/chunks`、`DELETE /knowledge/delete/filename`、`DELETE /knowledge/clean`、`GET /knowledge/image/{md5}/{filename}`、`GET /knowledge/images/all/{md5}` |
| 用户 | `POST /user/register/`、`POST /user/login/`、`POST /user/logout/`、`POST /user/refresh-token/`、`GET /user/detail/`、`PUT /user/update/`、`POST /user/change_password/`、`POST /file/upload/` |
| 健康检查 | `GET /health/live`、`GET /health/ready` |

### 2. 前端

```bash
cd front
npm install                 # 或 pnpm install
npm run dev                 # http://localhost:3000，接口代理到 127.0.0.1:8000
```

## License

MIT（遵循原项目许可证）
