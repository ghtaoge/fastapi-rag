# fastapi-rag ChromaDB Integration Design

**Goal:** Add ChromaDB as a real vector database engine to the fastapi-rag learning project, coexisting with the existing SimpleRagEngine (TF-vector + cosine similarity), so learners can compare "simulated" vs "real" vector retrieval side by side.

**Architecture:** Strategy pattern — define a `RagEngine` ABC with `reload()` and `ask()` methods. `SimpleRagEngine` and `ChromaRagEngine` each implement the ABC. FastAPI layer selects the engine via `RAG_ENGINE` env var (default: `simple`). No existing code changes.

**Tech Stack:** ChromaDB (pip install), all-MiniLM-L6-v2 default embedding (local, no API key), FastAPI, Pydantic

## Global Constraints

- Zero API keys required for default operation (SimpleRagEngine always works without any deps)
- ChromaDB default embedding (all-MiniLM-L6-v2) runs fully local, auto-downloads ~80MB on first use
- SimpleRagEngine code remains 100% unchanged — preserves "minimal implementation" learning value
- `chroma_db/` persistent directory excluded from git via .gitignore
- No personal information or company names in any public-facing file

---

## 1. Shared Types — RagEngine ABC

File: `app/rag.py` (modify existing file, add ABC at top)

The ABC defines the interface contract:

```python
class RagEngine(ABC):
    @abstractmethod
    def reload(self) -> int:
        """Reload knowledge base and return chunk count."""

    @abstractmethod
    def ask(self, question: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        """Full RAG pipeline: search + generate answer."""
```

`DocumentChunk` and `SearchResult` dataclasses remain in `rag.py` — both engines share them.

`SimpleRagEngine` simply inherits `RagEngine` and adds `(RagEngine)` to its class declaration. No other changes to its methods.

## 2. ChromaRagEngine — New File

File: `app/rag_chroma.py`

```python
class ChromaRagEngine(RagEngine):
    def __init__(self, knowledge_dir: Path, persist_dir: Path):
        self.knowledge_dir = knowledge_dir
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection("scrm-rag")
        self.chunks: list[DocumentChunk] = []  # for source tracking
        self.reload()

    def reload(self) -> int:
        # Clear existing collection, scan data/, chunk, embed via ChromaDB
        # Return chunk count

    def search(self, question: str, top_k: int = 3) -> list[SearchResult]:
        # Use ChromaDB collection.query() for similarity search
        # Return SearchResult list with scores

    def generate_answer(self, question: str, results: list[SearchResult]) -> str:
        # Template-based answer generation (same logic as SimpleRagEngine)
        # Note: "当前使用 ChromaDB 向量数据库检索" instead of "学习版"

    def ask(self, question: str, top_k: int = 3) -> tuple[str, list[SearchResult]]:
        results = self.search(question, top_k)
        answer = self.generate_answer(question, results)
        return answer, results
```

Key details:
- `chromadb.PersistentClient` — persists to `chroma_db/` directory, survives restarts
- `collection.query(query_texts=[question], n_results=top_k)` — ChromaDB handles embedding + search internally
- `generate_answer` uses same template pattern, but labels answer as "ChromaDB 向量检索" so learners see the difference
- `split_text()` reused from `rag.py` (import it)

## 3. FastAPI Layer — Engine Selection

File: `app/main.py` (modify)

Add engine selection logic:

```python
import os

RAG_ENGINE = os.getenv("RAG_ENGINE", "simple")  # "simple" | "chroma"

if RAG_ENGINE == "chroma":
    from app.rag_chroma import ChromaRagEngine
    CHROMA_DIR = BASE_DIR / "chroma_db"
    rag_engine = ChromaRagEngine(KNOWLEDGE_DIR, CHROMA_DIR)
else:
    rag_engine = SimpleRagEngine(KNOWLEDGE_DIR)
```

New endpoint:

```python
@app.get("/engines")
async def engines() -> dict:
    """Show current engine and available options."""
    return {
        "current": RAG_ENGINE,
        "available": ["simple", "chroma"],
    }
```

All existing endpoints (`/health`, `/reload`, `/ask`) remain unchanged — they call `rag_engine` regardless of which implementation is active.

## 4. Dependencies and Configuration

**requirements.txt** — add `chromadb>=0.5.0` (conditional, not needed for simple engine):

```
fastapi==0.115.6
uvicorn[standard]==0.34.0
pydantic==2.10.4
pytest==8.3.4
chromadb>=0.5.0
```

**.env.example** — add RAG_ENGINE:

```
APP_ENV=development
RAG_ENGINE=simple
```

**.gitignore** — add `chroma_db/`:

```
chroma_db/
```

## 5. Testing

**test_rag.py** — SimpleRagEngine test remains unchanged (no chromadb dependency).

**test_rag_chroma.py** — new file:

```python
from pathlib import Path
from app.rag_chroma import ChromaRagEngine

def test_chroma_engine_can_find_scrm_context(tmp_path):
    """Verify ChromaRagEngine retrieves SCRM context."""
    engine = ChromaRagEngine(Path("data"), tmp_path / "chroma_test")
    answer, results = engine.ask("RAG 可以用在 SCRM 的哪些场景？")
    assert results
    assert "SCRM" in answer

def test_chroma_engine_reload(tmp_path):
    """Verify reload returns chunk count."""
    engine = ChromaRagEngine(Path("data"), tmp_path / "chroma_test")
    count = engine.reload()
    assert count > 0

def test_chroma_persistent_client(tmp_path):
    """Verify ChromaDB persists data across engine instances."""
    engine1 = ChromaRagEngine(Path("data"), tmp_path / "chroma_persist")
    count1 = engine1.reload()
    engine2 = ChromaRagEngine(Path("data"), tmp_path / "chroma_persist")
    # engine2 should see existing data without full reload
    assert engine2.collection.count() == count1
```

ChromaDB tests use `tmp_path` fixture to avoid polluting the project directory.

## 6. README Update

Add a section explaining the dual-engine setup:

```
## 向量引擎切换

默认使用词频向量引擎（零依赖），可通过环境变量切换到 ChromaDB：

```bash
# 使用词频向量（默认）
RAG_ENGINE=simple uvicorn app.main:app --reload

# 使用 ChromaDB 向量数据库（首次运行自动下载 embedding 模型 ~80MB）
RAG_ENGINE=chroma uvicorn app.main:app --reload
```

两种引擎对比：
- **simple**：词频 + 余弦相似度，零依赖，适合理解 RAG 核心流程
- **chroma**：真实向量数据库 + embedding 模型，检索质量更高，适合体验生产级 RAG
```

## 7. File Change Summary

| File | Action | Purpose |
|------|--------|---------|
| `app/rag.py` | Modify | Add `RagEngine` ABC, `SimpleRagEngine` inherits it |
| `app/rag_chroma.py` | Create | `ChromaRagEngine` implementation |
| `app/main.py` | Modify | Engine selection via env var, `/engines` endpoint |
| `app/__init__.py` | No change | — |
| `requirements.txt` | Modify | Add `chromadb>=0.5.0` |
| `.env.example` | Modify | Add `RAG_ENGINE=simple` |
| `.gitignore` | Modify | Add `chroma_db/` |
| `README.md` | Modify | Add dual-engine explanation section |
| `tests/test_rag.py` | No change | SimpleRagEngine tests untouched |
| `tests/test_rag_chroma.py` | Create | ChromaRagEngine tests with tmp_path |
