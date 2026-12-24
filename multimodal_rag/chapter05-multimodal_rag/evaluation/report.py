"""评估报告：终端表格 + CSV + Plotly 图表。"""
import csv
import json
import os

import plotly.graph_objects as go

from config import EVAL_RESULTS_DIR


def print_comparison_table(results: dict):
    print("\n" + "=" * 70)
    print(f"{'策略':<18} {'Recall@K':>10} {'MRR':>10} {'KeywordHit':>12} {'Latency(ms)':>12}")
    print("-" * 70)
    for strategy, data in results.items():
        print(
            f"{strategy:<18} "
            f"{data['recall_at_k']:>10.4f} "
            f"{data['mrr']:>10.4f} "
            f"{data['keyword_hit_at_k']:>12.4f} "
            f"{data['avg_latency_ms']:>12.1f}"
        )
    print("=" * 70 + "\n")


def save_comparison_csv(results: dict, path: str | None = None) -> str:
    os.makedirs(EVAL_RESULTS_DIR, exist_ok=True)
    path = path or f"{EVAL_RESULTS_DIR}/comparison.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "recall_at_k", "mrr", "keyword_hit_at_k", "avg_latency_ms"])
        for strategy, data in results.items():
            writer.writerow([
                strategy, data["recall_at_k"], data["mrr"],
                data["keyword_hit_at_k"], data["avg_latency_ms"],
            ])
    return path


def make_metrics_chart(results: dict) -> go.Figure:
    strategies = list(results.keys())
    metrics = ["recall_at_k", "mrr", "keyword_hit_at_k"]
    labels = ["Recall@K", "MRR", "KeywordHit@K"]

    fig = go.Figure()
    for metric, label in zip(metrics, labels):
        fig.add_trace(go.Bar(
            name=label,
            x=strategies,
            y=[results[s][metric] for s in strategies],
        ))
    fig.update_layout(
        barmode="group",
        title="RAG 检索策略评估对比",
        xaxis_title="策略",
        yaxis_title="分数",
        yaxis_range=[0, 1.05],
        legend_title="指标",
    )
    return fig


def make_latency_chart(results: dict) -> go.Figure:
    strategies = list(results.keys())
    fig = go.Figure(go.Bar(
        x=strategies,
        y=[results[s]["avg_latency_ms"] for s in strategies],
        marker_color="#636EFA",
    ))
    fig.update_layout(
        title="检索延迟对比（毫秒）",
        xaxis_title="策略",
        yaxis_title="平均延迟 (ms)",
    )
    return fig


def make_retrieval_compare_chart(results: list[dict], title: str = "检索分数") -> go.Figure:
    """单策略检索结果水平条形图。"""
    labels = [
        f"{r['metadata'].get('file', '?')[:20]} ({r['score']:.3f})"
        for r in results
    ]
    scores = [r["score"] for r in results]
    fig = go.Figure(go.Bar(x=scores, y=labels, orientation="h"))
    fig.update_layout(title=title, xaxis_title="分数", yaxis_title="来源")
    return fig


def load_latest_results(path: str | None = None) -> dict | None:
    path = path or f"{EVAL_RESULTS_DIR}/latest.json"
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
