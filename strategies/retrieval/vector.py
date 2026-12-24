"""基线向量检索。"""
import numpy as np

from core.vector_db import VectorDB
from utils import embed_query, cosine_similarity_matrix


def _make_result(db: VectorDB, idx: int, score: float, scores_detail: dict | None = None) -> dict:
    meta = db.metadata[idx]
    result = {
        "chunk": db.chunks[idx],
        "metadata": meta,
        "score": float(score),
        "index": idx,
    }
    if scores_detail:
        result["scores_detail"] = scores_detail
    if meta.get("type") == "image":
        result["image_path"] = meta.get("image_path", "")
    return result


def vector_search(db: VectorDB, query: str, top_k: int) -> list[dict]:
    if db.vectors is None or len(db.chunks) == 0:
        return []

    q_vec = embed_query(query)
    scores = cosine_similarity_matrix(q_vec, db.vectors)
    top_k = min(top_k, len(db.chunks))
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append(_make_result(
            db, int(idx), float(scores[idx]),
            scores_detail={"vector": float(scores[idx])},
        ))
    return results
