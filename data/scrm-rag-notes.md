# SCRM RAG 学习知识库

RAG 是 Retrieval-Augmented Generation 的缩写，意思是检索增强生成。
它先从知识库中检索和问题相关的内容，再把这些内容作为上下文交给生成模型回答。

一个最小 RAG 程序通常包括文档加载、文本切块、向量化、相似度检索和答案生成。
生产环境中常见的向量数据库包括 Milvus、Chroma、Qdrant、Weaviate 和 Elasticsearch 向量检索。

在 SCRM 场景中，RAG 可以用于客服知识问答、订单规则解释、售后政策查询、客户运营 SOP 查询。
例如用户询问“退款超过 7 天还能处理吗”，系统可以先检索售后政策，再生成更准确的回答。

FastAPI 适合做轻量级 AI 接口服务，因为它启动快、类型提示友好，并且会自动生成 OpenAPI 文档。
开发阶段可以通过 `/docs` 页面直接调试接口。
