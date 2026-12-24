"""混合检索粗召回 + Rerank 精排（OpenMind 或 Hugging Face；失败时回退 Embedding）。"""
import threading

from config import HF_RERANK_MODEL, MODEL_BACKEND, RERANK_MODEL, RERANK_TOP_N, validate_model_backend
from core.vector_db import VectorDB
from strategies.retrieval.hybrid import hybrid_search
from strategies.retrieval.vector import _make_result
from utils import embed_query, embed_texts

_reranker = None
_reranker_attempted = False
_reranker_lock = threading.Lock()


def get_reranker():
    global _reranker, _reranker_attempted
    if _reranker_attempted:
        return _reranker
    with _reranker_lock:
        # 双重检查，避免并发首次请求重复加载
        if _reranker_attempted:
            return _reranker
        _reranker_attempted = True
        try:
            validate_model_backend()
            if MODEL_BACKEND == "local_api":
                from core.local_backend import load_hf_reranker

                print(f"[INFO] 加载 Rerank 模型: {HF_RERANK_MODEL}（backend=local_api）")
                _reranker = load_hf_reranker(HF_RERANK_MODEL)
            else:
                from core.openmind_loader import load_openmind_reranker

                print(f"[INFO] 加载 Rerank 模型: {RERANK_MODEL}（backend=openmind）")
                _reranker = load_openmind_reranker(RERANK_MODEL)
        except Exception as e:
            print(f"[WARN] Rerank 模型加载失败: {e}，将回退到 Embedding 重排")
            _reranker = None
        return _reranker


def _embedding_rerank(db: VectorDB, query: str, candidates: list[dict], top_k: int) -> list[dict]:
    q_vec = embed_query(query)
    chunks = [c["chunk"] for c in candidates]
    vecs = embed_texts(chunks)
    scores = vecs @ q_vec
    ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)[:top_k]
    results = []
    for cand, score in ranked:
        idx = cand["index"]
        detail = dict(cand.get("scores_detail", {}))
        detail["rerank"] = float(score)
        detail["rerank_fallback"] = 1.0
        results.append(_make_result(db, idx, float(score), scores_detail=detail))
    return results


def hybrid_rerank_search(
    db: VectorDB,
    query: str,
    top_k: int,
    rerank_top_n: int = RERANK_TOP_N,
) -> list[dict]:
    candidates = hybrid_search(db, query, top_k=min(rerank_top_n, len(db.chunks)))
    if not candidates:
        return []

    reranker = get_reranker()
    if reranker is None:
        print("[INFO] 使用 Embedding 轻量重排（Reranker 不可用）")
        return _embedding_rerank(db, query, candidates, top_k)

    pairs = [[query, c["chunk"]] for c in candidates]
    rerank_scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )[:top_k]

    results = []
    for cand, rscore in ranked:
        idx = cand["index"]
        detail = dict(cand.get("scores_detail", {}))
        detail["rerank"] = float(rscore)
        results.append(_make_result(db, idx, float(rscore), scores_detail=detail))
    return results
