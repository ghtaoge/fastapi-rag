"""一个不依赖外部大模型和向量数据库的最小 RAG 引擎。

RAG 的完整名字是 Retrieval-Augmented Generation，也就是"检索增强生成"。
它通常包含 4 个步骤：

1. 加载文档：把知识库中的资料读进程序。
2. 文档切块：把长文档拆成更适合检索的小片段。
3. 向量检索：把问题和文档片段转成向量，找出最相关的片段。
4. 生成回答：把检索到的片段作为上下文，交给大模型生成答案。

这个学习版为了让代码可以直接运行，没有接 OpenAI、Ollama、Milvus、Chroma 等外部服务。
它用"词频向量 + 余弦相似度"模拟向量检索，用一个模板函数模拟生成回答。
等你理解流程后，可以把 `embed_text` 换成真正的 embedding 模型，
把 `generate_answer` 换成真正的大模型调用。

项目还提供了 ChromaRagEngine（见 rag_chroma.py），使用真实的向量数据库和 embedding 模型，
可以通过环境变量 RAG_ENGINE=chroma 切换体验。
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


# 这个正则用于把中英文文本拆成"词"：
# - [a-zA-Z0-9_]+ 匹配英文单词、数字和下划线；
# - [\u4e00-\u9fff] 匹配单个中文汉字。
# 这是一个很朴素的 tokenizer，学习 RAG 流程足够用。
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


@dataclass
class DocumentChunk:
    """知识库中的一个小片段。

    RAG 检索时通常不会直接检索整篇文档，而是检索一个个 chunk。
    chunk 越小，命中的上下文越精确；chunk 越大，保留的信息越完整。
    """

    id: str
    source: str
    content: str
    embedding: dict[str, float]


@dataclass
class SearchResult:
    """一次检索命中的结果。"""

    chunk: DocumentChunk
    score: float


class RagEngine(ABC):
    """RAG 引擎的抽象接口。

    所有 RAG 引擎必须实现 reload 和 ask 方法。
    这样 FastAPI 层可以统一调用，不需要关心底层用的是词频向量还是 ChromaDB。
    """

    @abstractmethod
    def reload(self) -> int:
        """重新加载知识库，返回 chunk 数量。"""

    @abstractmethod
    def ask(self, question: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        """完整执行一次 RAG 问答流程：检索 + 生成。"""


def tokenize(text: str) -> list[str]:
    """把输入文本切成小 token。

    真实项目里一般会使用模型自带 tokenizer，或者中文分词库。
    这里保持最小实现：统一转小写，然后用正则提取 token。
    """

    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def embed_text(text: str) -> dict[str, float]:
    """把文本转成一个简单的"词频向量"。

    真正的 RAG 通常会使用 embedding 模型，把一句话变成几百到几千维的浮点向量。
    为了不依赖外部服务，本示例用词频来表示文本：
    - key 是 token；
    - value 是这个 token 在文本中出现的次数。
    """

    token_counts = Counter(tokenize(text))
    return {token: float(count) for token, count in token_counts.items()}


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    """计算两个稀疏向量之间的余弦相似度。

    余弦相似度越接近 1，代表两个文本方向越相似。
    如果一个向量为空，就无法比较，直接返回 0。
    """

    if not left or not right:
        return 0.0

    common_tokens = set(left).intersection(right)
    dot_product = sum(left[token] * right[token] for token in common_tokens)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))

    if left_norm == 0 or right_norm == 0:
        return 0.0

    return dot_product / (left_norm * right_norm)


def split_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    """把长文本切成多个带重叠的小片段。

    overlap 的作用是避免一句关键信息正好被切在两个 chunk 中间。
    例如第一个 chunk 的最后 40 个字符，会作为第二个 chunk 的开头。
    """

    normalized_text = text.strip()
    if not normalized_text:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(normalized_text):
        end = start + chunk_size
        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized_text):
            break

        start = end - overlap

    return chunks


class SimpleRagEngine(RagEngine):
    """最小 RAG 引擎（词频向量 + 余弦相似度）。

    这个类把"加载知识库、检索、生成回答"封装在一起。
    FastAPI 层只负责接收 HTTP 请求，不关心 RAG 内部细节。
    """

    def __init__(self, knowledge_dir: Path):
        """初始化 RAG 引擎，并立刻加载知识库。"""

        self.knowledge_dir = knowledge_dir
        self.chunks: list[DocumentChunk] = []
        self.reload()

    def reload(self) -> int:
        """重新读取知识库目录中的 Markdown 和 TXT 文件。

        当你修改 data 目录中的文件后，可以调用 `/reload` 接口重新建索引。
        返回值是当前索引里的 chunk 数量。
        """

        self.chunks.clear()

        for file_path in sorted(self.knowledge_dir.glob("*")):
            if file_path.suffix.lower() not in {".md", ".txt"}:
                continue

            text = file_path.read_text(encoding="utf-8")
            for index, chunk_text in enumerate(split_text(text)):
                chunk_id = f"{file_path.name}:{index + 1}"
                self.chunks.append(
                    DocumentChunk(
                        id=chunk_id,
                        source=file_path.name,
                        content=chunk_text,
                        embedding=embed_text(chunk_text),
                    )
                )

        return len(self.chunks)

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """根据用户问题检索最相关的 top_k 个知识片段。"""

        query_embedding = embed_text(question)
        scored_results = [
            SearchResult(
                chunk=chunk,
                score=cosine_similarity(query_embedding, chunk.embedding),
            )
            for chunk in self.chunks
        ]

        scored_results.sort(key=lambda result: result.score, reverse=True)
        return [result for result in scored_results[:top_k] if result.score > 0]

    def generate_answer(self, question: str, results: list[SearchResult]) -> str:
        """根据检索结果生成回答。

        真实项目里，这里会把 question 和 results 拼成 prompt，然后调用大模型。
        本示例为了保持最小可运行，直接用模板把检索到的上下文整理成答案。
        """

        if not results:
            return "知识库中没有检索到相关内容，可以补充文档后再提问。"

        context = "\n\n".join(
            f"[来源：{result.chunk.source}，相关度：{result.score:.3f}]\n{result.chunk.content}"
            for result in results
        )

        return (
            f"问题：{question}\n\n"
            "根据知识库中检索到的内容，可以参考以下信息：\n\n"
            f"{context}\n\n"
            "学习提示：当前示例没有接入真实大模型，所以回答是检索上下文的整理结果。"
        )

    def ask(self, question: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        """完整执行一次 RAG 问答流程。"""

        results = self.search(question=question, top_k=top_k)
        answer = self.generate_answer(question=question, results=results)
        return answer, results
