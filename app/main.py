"""FastAPI 对外接口层。

这个文件只负责 HTTP API：
- 接收用户问题；
- 调用 RAG 引擎；
- 把答案和引用来源返回给前端或调用方。

支持两种 RAG 引擎，通过环境变量 RAG_ENGINE 切换：
- simple（默认）：词频向量 + 余弦相似度，零外部依赖
- chroma：ChromaDB + all-MiniLM-L6-v2 embedding 模型，真实向量检索

启动命令：
    uvicorn app.main:app --reload

切换引擎：
    RAG_ENGINE=simple uvicorn app.main:app --reload
    RAG_ENGINE=chroma uvicorn app.main:app --reload
"""

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.rag import RagEngine, SimpleRagEngine


# 计算项目根目录。
# 当前文件路径是 fastapi-rag/app/main.py，
# parent.parent 就是 fastapi-rag。
BASE_DIR = Path(__file__).resolve().parent.parent

# data 目录就是我们的本地知识库。
# 你可以把 .md 或 .txt 文件放进去，然后调用 /reload 重新加载。
KNOWLEDGE_DIR = BASE_DIR / "data"

# 通过环境变量选择 RAG 引擎。
# 默认使用 simple（词频向量），切换到 chroma 需要安装 chromadb。
RAG_ENGINE_TYPE = os.getenv("RAG_ENGINE", "simple")  # "simple" | "chroma"

if RAG_ENGINE_TYPE == "chroma":
    from app.rag_chroma import ChromaRagEngine

    CHROMA_DIR = BASE_DIR / "chroma_db"
    rag_engine: RagEngine = ChromaRagEngine(KNOWLEDGE_DIR, CHROMA_DIR)
else:
    rag_engine: RagEngine = SimpleRagEngine(KNOWLEDGE_DIR)


class AskRequest(BaseModel):
    """问答接口的请求体。"""

    question: str = Field(..., min_length=1, description="用户提出的问题")
    top_k: int = Field(3, ge=1, le=10, description="最多检索几个相关片段")


class SourceResponse(BaseModel):
    """返回给调用方的引用来源。"""

    id: str = Field(..., description="chunk 唯一编号")
    source: str = Field(..., description="来源文件名")
    score: float = Field(..., description="检索相似度分数")
    content: str = Field(..., description="命中的知识片段内容")


class AskResponse(BaseModel):
    """问答接口的响应体。"""

    answer: str = Field(..., description="RAG 生成或整理出的答案")
    sources: list[SourceResponse] = Field(..., description="答案参考的知识来源")


class ReloadResponse(BaseModel):
    """重载知识库接口的响应体。"""

    chunk_count: int = Field(..., description="重载后索引中的 chunk 数量")


class EnginesResponse(BaseModel):
    """引擎信息接口的响应体。"""

    current: str = Field(..., description="当前使用的引擎名称")
    available: list[str] = Field(..., description="可用的引擎列表")


# 创建 FastAPI 应用实例。
# title 和 description 会展示在 /docs 自动接口文档中。
app = FastAPI(
    title="FastAPI RAG Demo",
    description="一个用于学习 RAG 流程的 FastAPI 示例 — 支持词频向量引擎和 ChromaDB 向量引擎切换",
    version="0.2.0",
)


@app.get("/health")
async def health() -> dict[str, str]:
    """健康检查接口。

    部署服务时，网关、负载均衡或监控系统常用这个接口判断服务是否存活。
    """

    return {"status": "ok"}


@app.get("/engines", response_model=EnginesResponse)
async def engines() -> EnginesResponse:
    """查看当前 RAG 引擎和可用选项。

    返回当前激活的引擎名称（simple 或 chroma）和所有可用引擎列表。
    """

    return EnginesResponse(current=RAG_ENGINE_TYPE, available=["simple", "chroma"])


@app.post("/reload", response_model=ReloadResponse)
async def reload_knowledge_base() -> ReloadResponse:
    """重新加载知识库。

    修改 data 目录中的 .md 或 .txt 文件后，不需要重启服务，
    调用这个接口即可把新内容重新读入内存（或 ChromaDB）。
    """

    chunk_count = rag_engine.reload()
    return ReloadResponse(chunk_count=chunk_count)


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    """RAG 问答接口。

    这个接口对应 RAG 的在线查询流程：
    1. 接收用户问题；
    2. 检索最相关的知识片段；
    3. 根据片段组织答案；
    4. 返回答案和引用来源。

    无论使用 simple 还是 chroma 引擎，接口行为完全一致。
    """

    answer, results = rag_engine.ask(
        question=request.question,
        top_k=request.top_k,
    )

    sources = [
        SourceResponse(
            id=result.chunk.id,
            source=result.chunk.source,
            score=result.score,
            content=result.chunk.content,
        )
        for result in results
    ]

    return AskResponse(answer=answer, sources=sources)
