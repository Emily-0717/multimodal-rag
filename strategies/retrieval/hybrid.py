"""BM25 + 向量混合检索。"""
import json
import os

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from config import DB_PATH, HYBRID_ALPHA
from core.vector_db import VectorDB
from strategies.retrieval.vector import _make_result
from utils import embed_query, cosine_similarity_matrix


def _tokenize(text: str) -> list[str]:
    return list(jieba.cut_for_search(text))


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    min_s, max_s = scores.min(), scores.max()
    if max_s - min_s < 1e-9:
        return np.ones_like(scores)
    return (scores - min_s) / (max_s - min_s)


def _load_or_build_bm25(db: VectorDB, db_path: str = DB_PATH) -> BM25Okapi:
    cache_path = f"{db_path}/bm25_cache.json"
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached) == len(db.chunks):
            return BM25Okapi(cached)

    tokenized = [_tokenize(c) for c in db.chunks]
    os.makedirs(db_path, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(tokenized, f, ensure_ascii=False)
    return BM25Okapi(tokenized)


def hybrid_search(db: VectorDB, query: str, top_k: int,
                  alpha: float = HYBRID_ALPHA, db_path: str = DB_PATH) -> list[dict]:
    if db.vectors is None or len(db.chunks) == 0:
        return []

    q_vec = embed_query(query)
    vector_scores = cosine_similarity_matrix(q_vec, db.vectors)

    bm25 = _load_or_build_bm25(db, db_path)
    bm25_scores = np.array(bm25.get_scores(_tokenize(query)), dtype=float)

    norm_vector = _normalize_scores(vector_scores)
    norm_bm25 = _normalize_scores(bm25_scores)
    final_scores = alpha * norm_vector + (1 - alpha) * norm_bm25

    top_k = min(top_k, len(db.chunks))
    top_indices = np.argsort(final_scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append(_make_result(
            db, int(idx), float(final_scores[idx]),
            scores_detail={
                "vector": float(norm_vector[idx]),
                "bm25": float(norm_bm25[idx]),
                "final": float(final_scores[idx]),
            },
        ))
    return results
