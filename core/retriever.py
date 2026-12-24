"""
core/retriever.py —— 检索工厂
按 RAG_STRATEGY 分发到 baseline / hybrid / hybrid_rerank
"""
from config import DB_PATH, RAG_STRATEGY, TOP_K
from core.vector_db import VectorDB
from strategies.retrieval.hybrid import hybrid_search
from strategies.retrieval.rerank import hybrid_rerank_search
from strategies.retrieval.vector import vector_search

STRATEGIES = ("baseline", "hybrid", "hybrid_rerank")


class Retriever:
    def __init__(self, db: VectorDB | None = None, db_path: str = DB_PATH,
                 strategy: str | None = None):
        self.db = db if db is not None else VectorDB.load(db_path)
        self.strategy = strategy or RAG_STRATEGY
        self.db_path = db_path

    def search(self, query: str, top_k: int = TOP_K, strategy: str | None = None) -> list[dict]:
        strat = strategy or self.strategy
        if strat == "baseline":
            return vector_search(self.db, query, top_k)
        if strat == "hybrid":
            return hybrid_search(self.db, query, top_k, db_path=self.db_path)
        if strat == "hybrid_rerank":
            return hybrid_rerank_search(self.db, query, top_k)
        raise ValueError(f"未知检索策略: {strat}，可选: {STRATEGIES}")

    def compare(self, query: str, top_k: int = TOP_K,
                strategies: tuple[str, ...] = ("baseline", "hybrid_rerank")) -> dict[str, list[dict]]:
        return {s: self.search(query, top_k=top_k, strategy=s) for s in strategies}

    def format_results(self, results: list[dict]) -> str:
        lines = []
        for i, r in enumerate(results, 1):
            src = r["metadata"].get("file", r["metadata"].get("source", "?"))
            typ = r["metadata"].get("type", "?")
            score = r["score"]
            detail = r.get("scores_detail", {})
            detail_str = " | ".join(f"{k}={v:.4f}" for k, v in detail.items()) if detail else ""
            lines.append(f"[{i}] 来源: {src} | 类型: {typ} | 分数: {score:.4f} {detail_str}")
            lines.append(f"    {r['chunk'][:150].replace(chr(10), ' ')}...")
        return "\n".join(lines)
