# FastAPI RAG

这是一个用于学习 RAG 流程的 FastAPI 示例，支持两种向量引擎切换。

默认使用"词频向量 + 余弦相似度"模拟检索流程（零外部依赖），也可以切换到 ChromaDB + embedding 模型体验真实向量检索。

## 目录结构

```text
fastapi-rag/
  app/
    main.py           # FastAPI 接口层 — 支持引擎切换
    rag.py            # 最小 RAG 引擎（词频向量）+ RagEngine 抽象接口
    rag_chroma.py     # ChromaDB RAG 引擎（真实向量数据库）
  data/
    scrm-rag-notes.md  # 示例知识库
  tests/
    test_rag.py        # 词频引擎测试
    test_rag_chroma.py # ChromaDB 引擎测试
  requirements.txt
```

## 安装依赖

```bash
cd fastapi-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> 注意：`chromadb` 依赖较重（包含 all-MiniLM-L6-v2 embedding 模型约 80MB）。
> 如果你只想学习词频向量引擎，可以先不安装 chromadb，用 `RAG_ENGINE=simple` 运行。

## 启动服务

```bash
# 使用词频向量引擎（默认，零外部依赖）
uvicorn app.main:app --reload

# 使用 ChromaDB 向量数据库（首次运行自动下载 embedding 模型 ~80MB）
RAG_ENGINE=chroma uvicorn app.main:app --reload
```

启动后打开：

- 接口文档：http://127.0.0.1:8000/docs
- 健康检查：http://127.0.0.1:8000/health
- 引擎信息：http://127.0.0.1:8000/engines

## 向量引擎对比

| 引擎 | 向量方法 | 依赖 | 检索质量 | 适用场景 |
|------|---------|------|---------|---------|
| **simple**（默认） | 词频 + 余弦相似度 | 无 | 中等（词面匹配） | 理解 RAG 核心流程 |
| **chroma** | ChromaDB + all-MiniLM-L6-v2 | chromadb | 高（语义理解） | 体验生产级向量检索 |

切换引擎只需改一个环境变量，**接口行为完全一致**：
- `/ask` — 问答
- `/reload` — 重载知识库
- `/engines` — 查看当前引擎

## 测试问答

```bash
curl -X POST http://127.0.0.1:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"RAG 可以用在 SCRM 的哪些场景？\",\"top_k\":3}"
```

## 运行测试

```bash
python -m pytest
```

> 词频引擎测试不依赖 chromadb，任何时候都能跑。
> ChromaDB 测试需要先 `pip install chromadb`。

## 学习路线

1. 先读 `app/rag.py`，理解 RAG 的加载、切块、向量化、检索和生成。
2. 再读 `app/rag_chroma.py`，对比"真实向量检索"和"词频模拟检索"的区别。
3. 修改 `data/scrm-rag-notes.md` 后调用 `/reload`，观察检索结果变化。
4. 切换引擎对比：用同一个问题分别用 simple 和 chroma 查询，看答案差异。
5. 后续可以把 `generate_answer` 替换为真实大模型调用（OpenAI、Dify、Coze 等）。

## 开源安全说明

- 示例知识库只包含虚构学习内容，不包含真实客户数据。
- 默认不需要任何 API Key，也不读取 `.env`。
- ChromaDB embedding 模型完全本地运行，无需联网。
- 如果后续接入真实大模型，请把密钥放在本地 `.env` 中，不要提交到 GitHub。
