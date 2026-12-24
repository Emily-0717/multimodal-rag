"""RAG 检索评估器：Recall@K、MRR、KeywordHit、Latency。"""
import json
import os
import time
from pathlib import Path

from config import BENCHMARK_PATH, DB_PATH, EVAL_RESULTS_DIR, TOP_K
from core.retriever import Retriever, STRATEGIES
from core.vector_db import VectorDB


def load_benchmark(path: str = BENCHMARK_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _source_hit(result: dict, expected_sources: list[str]) -> bool:
    file_name = result["metadata"].get("file", "")
    source = result["metadata"].get("source", "")
    for exp in expected_sources:
        if exp in file_name or exp in source or file_name.endswith(exp):
            return True
    return False


def _matched_sources(results: list[dict], expected_sources: list[str]) -> set[str]:
    """返回 Top-K 中实际召回到的预期来源。"""
    matched: set[str] = set()
    for result in results:
        for source in expected_sources:
            if _source_hit(result, [source]):
                matched.add(source)
    return matched


def score_retrieval(results: list[dict], expected_sources: list[str]) -> dict:
    """计算单次检索相对预期来源的 Recall@K 与 MRR。"""
    expected = list(dict.fromkeys(expected_sources))
    hit_rank = next(
        (
            rank
            for rank, result in enumerate(results, 1)
            if _source_hit(result, expected)
        ),
        None,
    )
    matched_sources = _matched_sources(results, expected)
    recall = len(matched_sources) / len(expected) if expected else 0.0
    return {
        "recall_at_k": recall,
        "mrr": 1.0 / hit_rank if hit_rank else 0.0,
        "hit_rank": hit_rank,
        "matched_sources": sorted(matched_sources),
        "expected_source_count": len(expected),
    }


def _keyword_hit(result: dict, keywords: list[str]) -> bool:
    text = result["chunk"].lower()
    for kw in keywords:
        if kw.lower() in text:
            return True
    return False


def evaluate_strategy(retriever: Retriever, benchmark: list[dict],
                      strategy: str, top_k: int = TOP_K) -> dict:
    recalls, mrrs, keyword_hits, latencies = [], [], [], []
    details = []

    for item in benchmark:
        t0 = time.perf_counter()
        results = retriever.search(item["question"], top_k=top_k, strategy=strategy)
        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)

        expected = item.get("expected_sources", [])
        keywords = item.get("expected_keywords", [])

        metrics = score_retrieval(results, expected)
        recalls.append(metrics["recall_at_k"])
        mrrs.append(metrics["mrr"])

        kw_hit = (
            any(_keyword_hit(r, keywords) for r in results)
            if keywords
            else metrics["recall_at_k"]
        )
        keyword_hits.append(1.0 if kw_hit else 0.0)

        details.append({
            "id": item["id"],
            "question": item["question"],
            "strategy": strategy,
            "recall": metrics["recall_at_k"],
            "mrr": mrrs[-1],
            "keyword_hit": keyword_hits[-1],
            "latency_ms": latency,
            "hit_rank": metrics["hit_rank"],
            "top_source": results[0]["metadata"].get("file") if results else None,
            "matched_sources": metrics["matched_sources"],
            "expected_source_count": metrics["expected_source_count"],
        })

    return {
        "strategy": strategy,
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0,
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0,
        "keyword_hit_at_k": sum(keyword_hits) / len(keyword_hits) if keyword_hits else 0,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
        "top_k": top_k,
        "num_questions": len(benchmark),
        "details": details,
    }


def run_evaluation(strategies: tuple[str, ...] | None = None,
                   db_path: str = DB_PATH, top_k: int = TOP_K) -> dict:
    if not VectorDB().exists(db_path):
        raise FileNotFoundError("向量库不存在，请先运行 python main.py index")

    strategies = strategies or STRATEGIES
    benchmark = load_benchmark()
    retriever = Retriever(db_path=db_path)

    results = {}
    for strategy in strategies:
        print(f"[EVAL] 评估策略: {strategy}")
        results[strategy] = evaluate_strategy(retriever, benchmark, strategy, top_k)

    os.makedirs(EVAL_RESULTS_DIR, exist_ok=True)
    out_path = f"{EVAL_RESULTS_DIR}/latest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results
