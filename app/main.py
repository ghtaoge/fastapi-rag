"""FastAPI 对外接口层。

这个文件只负责 HTTP API：
- 接收用户问题；
- 调用 RAG 引擎；
- 把答案和引用来源返回给前端或调用方。

启动命令：
    uvicorn app.main:app --reload
"""

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.rag import SimpleRagEngine


# 计算项目根目录。
# 当前文件路径是 fastapi-rag-demo/app/main.py，
# parent.parent 就是 fastapi-rag-demo。
BASE_DIR = Path(__file__).resolve().parent.parent

# data 目录就是我们的本地知识库。
# 你可以把 .md 或 .txt 文件放进去，然后调用 /reload 重新加载。
KNOWLEDGE_DIR = BASE_DIR / "data"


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


# 创建 FastAPI 应用实例。
# title 和 description 会展示在 /docs 自动接口文档中。
app = FastAPI(
    title="Minimal FastAPI RAG Demo",
    description="一个用于学习 RAG 流程的最小 FastAPI 示例",
    version="0.1.0",
)

# 创建全局 RAG 引擎。
# 应用启动时会自动扫描 data 目录并建立内存索引。
rag_engine = SimpleRagEngine(KNOWLEDGE_DIR)


@app.get("/health")
async def health() -> dict[str, str]:
    """健康检查接口。

    部署服务时，网关、负载均衡或监控系统常用这个接口判断服务是否存活。
    """

    return {"status": "ok"}


@app.post("/reload", response_model=ReloadResponse)
async def reload_knowledge_base() -> ReloadResponse:
    """重新加载知识库。

    修改 data 目录中的 .md 或 .txt 文件后，不需要重启服务，
    调用这个接口即可把新内容重新读入内存。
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
