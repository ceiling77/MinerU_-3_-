"""
RAG 混合检索器
向量检索 (BGE-M3) + BM25 关键词检索，通过 RRF 融合排序
"""
import os
from pathlib import Path
from src.config import get_rag_config, find_model


class KnowledgeRetriever:

    def __init__(self, vectordb_path: str = None, embed_model_path: str = None):
        cfg = get_rag_config()
        self.vectordb_path = vectordb_path or cfg.get("vectordb_path", "data/vectordb")
        self.top_k = cfg.get("top_k", 5)

        # 嵌入模型路径：优先参数 > 配置 > 模型目录
        if embed_model_path is None:
            embed_name = cfg.get("embed", {}).get("model", "bge-m3") if isinstance(cfg.get("embed"), dict) else "bge-m3"
            embed_model_path = find_model([embed_name, "BAAI/bge-m3"])
        self.embed_model_path = embed_model_path

        self._client = None
        self._embedder = None
        self._bm25: dict[str, object] = {}
        self._docs: dict[str, list[str]] = {}

    def _get_client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=self.vectordb_path)
        return self._client

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                self.embed_model_path, device="auto", trust_remote_code=True
            )
        return self._embedder

    def retrieve(self, query: str, collection: str, top_k: int = None) -> str:
        """返回拼接后的检索结果文本（供 LLM prompt 使用）"""
        k = top_k or self.top_k
        vector_results = self._vector_search(query, collection, k)
        bm25_results = self._bm25_search(query, collection, k)
        merged = self._rrf_merge(vector_results, bm25_results, k)
        return "\n\n---\n\n".join(merged) if merged else "（未找到相关标准条文）"

    def _vector_search(self, query: str, collection: str, k: int) -> list[str]:
        try:
            col = self._get_client().get_collection(collection)
        except Exception:
            return []
        emb = self._get_embedder().encode([query], normalize_embeddings=True).tolist()
        results = col.query(query_embeddings=emb, n_results=min(k, col.count()))
        return results["documents"][0] if results.get("documents") else []

    def _bm25_search(self, query: str, collection: str, k: int) -> list[str]:
        if collection not in self._bm25:
            self._build_bm25(collection)
        if collection not in self._bm25:
            return []
        import jieba
        tokens = list(jieba.cut(query))
        scores = self._bm25[collection].get_scores(tokens)
        docs = self._docs[collection]
        ranked = sorted(zip(scores, docs), reverse=True)
        return [d for _, d in ranked[:k] if _ > 0]

    def _build_bm25(self, collection: str):
        try:
            col = self._get_client().get_collection(collection)
            docs = col.get()["documents"]
            self._docs[collection] = docs
            import jieba
            from rank_bm25 import BM25Okapi
            tokenized = [list(jieba.cut(d)) for d in docs]
            self._bm25[collection] = BM25Okapi(tokenized)
        except Exception:
            pass

    def _rrf_merge(self, list_a: list[str], list_b: list[str], k: int,
                   rrf_k: int = 60) -> list[str]:
        """Reciprocal Rank Fusion"""
        scores: dict[str, float] = {}
        for rank, doc in enumerate(list_a):
            scores[doc] = scores.get(doc, 0) + 1 / (rrf_k + rank + 1)
        for rank, doc in enumerate(list_b):
            scores[doc] = scores.get(doc, 0) + 1 / (rrf_k + rank + 1)
        return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])][:k]

    def collection_exists(self, collection: str) -> bool:
        try:
            self._get_client().get_collection(collection)
            return True
        except Exception:
            return False
