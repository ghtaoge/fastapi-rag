# Contributing

Thanks for improving this minimal FastAPI RAG demo.

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Before Opening A Pull Request

- Keep the example small and beginner friendly.
- Add clear comments when introducing new RAG concepts.
- Do not commit secrets, real customer data, private URLs, or local cache files.
- Run the smoke test:

```bash
python -m pytest
```
