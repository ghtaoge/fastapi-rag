from pathlib import Path

from app.rag import SimpleRagEngine


def test_rag_engine_can_find_scrm_context() -> None:
    """验证示例知识库可以检索到 SCRM 场景相关内容。"""

    engine = SimpleRagEngine(Path("data"))

    answer, results = engine.ask("RAG 可以用在 SCRM 的哪些场景？")

    assert results
    assert "SCRM" in answer
    assert "客服知识问答" in answer
