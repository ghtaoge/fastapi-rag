"""使用 ChromaDB 向量数据库的 RAG 引擎。

和 SimpleRagEngine（词频向量）相比，这个引擎使用真正的向量数据库和 embedding 模型：
- ChromaDB 做向量存储和检索；
- all-MiniLM-L6-v2 做 embedding（ChromaDB 默认，约 80MB，首次运行自动下载）；
- 检索质量更高，语义理解更准确。

通过环境变量 RAG_ENGINE=chroma 切换到这个引擎。

学习建议：
- 先理解 SimpleRagEngine 的核心流程（加载→切块→向量化→检索→生成）；
- 再对比 ChromaRagEngine，看真实向量数据库和 embedding 模型带来的检索质量提升；
- 两个引擎的代码结构几乎一致，差别只在"向量化"和"检索"两个步骤的实现。
"""

from __future__ import annotations

from pathlib import Path

import chromadb

from app.rag import DocumentChunk, RagEngine, SearchResult, split_text


class ChromaRagEngine(RagEngine):
    """基于 ChromaDB 的 RAG 引擎。

    用 PersistentClient 把向量数据持久化到本地目录，
    重启服务时不需要重新向量化（除非调用 /reload 重建索引）。
    """

    def __init__(self, knowledge_dir: Path, persist_dir: Path):
        """初始化 ChromaDB RAG 引擎。

        Args:
            knowledge_dir: 知识库目录（和 SimpleRagEngine 一样，扫描 .md/.txt 文件）。
            persist_dir: ChromaDB 持久化目录（向量数据存这里）。
        """

        self.knowledge_dir = knowledge_dir
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name="scrm-rag",
            metadata={"hnsw:space": "cosine"},
        )
        # 保存 chunk 列表，用于在检索结果中返回原文内容。
        # ChromaDB 只存向量和 metadata，原文需要我们自己管理。
        self.chunks: list[DocumentChunk] = []
        self.reload()

    def reload(self) -> int:
        """重新加载知识库到 ChromaDB。

        步骤：
        1. 删除旧 collection（如果有）；
        2. 扫描 data 目录中的 .md/.txt 文件；
        3. 切块；
        4. 把切块交给 ChromaDB，它会自动用默认 embedding 模型向量化；
        5. 返回 chunk 数量。
        """

        self.chunks.clear()

        # 删除旧 collection 再重建，确保数据完全刷新。
        try:
            self.client.delete_collection("scrm-rag")
        except ValueError:
            # collection 不存在时 delete_collection 会抛 ValueError，忽略即可。
            pass

        self.collection = self.client.get_or_create_collection(
            name="scrm-rag",
            metadata={"hnsw:space": "cosine"},
        )

        # 扫描知识库文件，切块，入库。
        all_ids: list[str] = []
        all_documents: list[str] = []
        all_metadatas: list[dict[str, str]] = []

        for file_path in sorted(self.knowledge_dir.glob("*")):
            if file_path.suffix.lower() not in {".md", ".txt"}:
                continue

            text = file_path.read_text(encoding="utf-8")
            for index, chunk_text in enumerate(split_text(text)):
                chunk_id = f"{file_path.name}:{index + 1}"

                # 保存原文到 chunks 列表，用于检索时返回内容。
                self.chunks.append(
                    DocumentChunk(
                        id=chunk_id,
                        source=file_path.name,
                        content=chunk_text,
                        embedding={},  # ChromaDB 管理 embedding，不需要我们自己存。
                    )
                )

                # ChromaDB 会自动对 documents 做 embedding，不需要手动计算。
                all_ids.append(chunk_id)
                all_documents.append(chunk_text)
                all_metadatas.append({"source": file_path.name})

        if all_ids:
            self.collection.add(
                ids=all_ids,
                documents=all_documents,
                metadatas=all_metadatas,
            )

        return len(self.chunks)

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        """用 ChromaDB 做向量相似度检索。

        ChromaDB 的 query 方法会：
        1. 自动把 question 转成 embedding 向量；
        2. 在 collection 中找到最相似的 top_k 个文档；
        3. 返回 id、distance、document、metadata。

        distance 越小越相似（cosine space 下 distance = 1 - similarity）。
        我们把 similarity 转换回来：similarity = 1 - distance。
        """

        if not self.chunks:
            return []

        # top_k 不能超过 collection 中的文档数量。
        actual_top_k = min(top_k, len(self.chunks))

        results = self.collection.query(
            query_texts=[question],
            n_results=actual_top_k,
        )

        # ChromaDB query 返回格式：
        # {
        #   "ids": [["chunk1", "chunk2", ...]],
        #   "distances": [[0.12, 0.34, ...]],
        #   "documents": [["原文1", "原文2", ...]],
        #   "metadatas": [[{"source": "xxx.md"}, ...]],
        # }
        # 注意：每个字段都是嵌套列表，第一层是 query 数量（我们只传了 1 个 question）。

        search_results: list[SearchResult] = []

        ids = results["ids"][0]
        distances = results["distances"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        # 构建一个 id → chunk 的映射，方便根据检索结果的 id 找到原文。
        chunk_map = {chunk.id: chunk for chunk in self.chunks}

        for i, chunk_id in enumerate(ids):
            # cosine space: distance = 1 - similarity, 所以 similarity = 1 - distance。
            similarity = 1.0 - distances[i]

            chunk = chunk_map.get(chunk_id)
            if chunk is None:
                # 如果 chunk_map 中没有，用 ChromaDB 返回的 document 和 metadata 构建。
                chunk = DocumentChunk(
                    id=chunk_id,
                    source=metadatas[i].get("source", ""),
                    content=documents[i],
                    embedding={},
                )

            search_results.append(SearchResult(chunk=chunk, score=similarity))

        return search_results

    def generate_answer(self, question: str, results: list[SearchResult]) -> str:
        """根据检索结果生成回答。

        和 SimpleRagEngine 的 generate_answer 逻辑相同，
        只是把"学习版"标签换成"ChromaDB 向量数据库"，方便对比两种引擎的输出。
        """

        if not results:
            return "知识库中没有检索到相关内容，可以补充文档后再提问。"

        context = "\n\n".join(
            f"[来源：{result.chunk.source}，相关度：{result.score:.3f}]\n{result.chunk.content}"
            for result in results
        )

        return (
            f"问题：{question}\n\n"
            "根据知识库中检索到的内容（使用 ChromaDB 向量数据库），可以参考以下信息：\n\n"
            f"{context}\n\n"
            "学习提示：当前使用 ChromaDB + all-MiniLM-L6-v2 embedding 模型检索，"
            "语义理解比词频向量更准确。"
        )

    def ask(self, question: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        """完整执行一次 RAG 问答流程：检索 + 生成。"""

        results = self.search(question=question, top_k=top_k)
        answer = self.generate_answer(question=question, results=results)
        return answer, results
