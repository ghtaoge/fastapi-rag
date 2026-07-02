# FastAPI RAG

这是一个用于学习 RAG 流程的最小 FastAPI 示例。

它故意不依赖外部大模型和向量数据库，而是用“词频向量 + 余弦相似度”模拟检索流程，方便先理解核心概念。

## 目录结构

```text
fastapi-rag/
  app/
    main.py        # FastAPI 接口层
    rag.py         # 最小 RAG 引擎
  data/
    scrm-rag-notes.md
  requirements.txt
```

## 安装依赖

```bash
cd fastapi-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 启动服务

```bash
uvicorn app.main:app --reload
```

启动后打开：

- 接口文档：http://127.0.0.1:8000/docs
- 健康检查：http://127.0.0.1:8000/health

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

## 学习路线

1. 先读 `app/main.py`，理解 FastAPI 如何暴露接口。
2. 再读 `app/rag.py`，理解 RAG 的加载、切块、向量化、检索和生成。
3. 修改 `data/scrm-rag-notes.md` 后调用 `/reload`，观察检索结果变化。
4. 后续可以把 `embed_text` 替换为真正的 embedding 模型，把 `generate_answer` 替换为真实大模型调用。

## 开源安全说明

- 示例知识库只包含虚构学习内容，不包含真实客户数据。
- 默认不需要任何 API Key，也不读取 `.env`。
- 如果后续接入真实大模型，请把密钥放在本地 `.env` 中，不要提交到 GitHub。
