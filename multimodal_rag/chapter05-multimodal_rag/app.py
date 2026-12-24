"""Gradio 可视化面板：问答对话、建库管理、检索对比、评估看板。"""
import html
import os
import time
from pathlib import Path

from config import (
    CAPTION_BACKEND,
    CHUNK_STRATEGY,
    DATA_PATH,
    DEEPSEEK_API_KEY,
    DB_PATH,
    HF_EMBEDDING_MODEL,
    LLM_API_KEY,
    MODEL_BACKEND,
    MULTIMODAL_MODE,
    RAG_STRATEGY,
    TOP_K,
    UPLOAD_DIR,
)

# 必须在导入 Gradio 及其依赖前加载配置，使 huggingface_hub 读取到 HF_ENDPOINT。
import gradio as gr

from app.upload_utils import run_upload_and_index
from core.retriever import STRATEGIES

_retriever = None

# Chatbot 使用 tuples 格式，避免 messages schema 触发 gradio_client 崩溃
ChatHistory = list[list[str | None]]


def _prepare_space_env() -> None:
    """魔乐空间 / 代理环境下，保证 localhost 健康检查不被代理劫持。"""
    for key in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(key, "")
        parts = [p.strip() for p in current.split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost", "0.0.0.0"):
            if host not in parts:
                parts.append(host)
        os.environ[key] = ",".join(parts)


def _patch_gradio_client_schema() -> None:
    """
    修复旧版 gradio_client：additionalProperties:true 会被当成 schema 递归解析，
    触发 TypeError: argument of type 'bool' is not iterable，导致首页 500。
    """
    try:
        from gradio_client import utils as client_utils
    except Exception as e:
        print(f"[WARN] 无法导入 gradio_client.utils: {e}")
        return

    original_get_type = client_utils.get_type
    original_convert = client_utils._json_schema_to_python_type

    def _safe_get_type(schema):
        if isinstance(schema, bool):
            return "any" if schema else "never"
        if not isinstance(schema, dict):
            return "any"
        return original_get_type(schema)

    def _safe_convert(schema, defs):
        if isinstance(schema, bool):
            return "Any" if schema else "None"
        if not isinstance(schema, dict):
            return "Any"
        # 旧版会把 additionalProperties:true 直接递归；先规范化
        if "additionalProperties" in schema and isinstance(schema["additionalProperties"], bool):
            schema = dict(schema)
            if schema["additionalProperties"]:
                schema["additionalProperties"] = {}
            else:
                schema = {k: v for k, v in schema.items() if k != "additionalProperties"}
        try:
            return original_convert(schema, defs)
        except TypeError:
            return "Any"

    def _safe_json_schema_to_python_type(schema):
        defs = schema.get("$defs") if isinstance(schema, dict) else None
        type_str = _safe_convert(schema, defs)
        current = getattr(client_utils, "CURRENT_FILE_DATA_FORMAT", "")
        if current:
            type_str = type_str.replace(current, "filepath")
        for fmt in getattr(client_utils, "FILE_DATA_FORMATS", []):
            type_str = type_str.replace(fmt, "filepath")
        return type_str

    client_utils.get_type = _safe_get_type
    client_utils._json_schema_to_python_type = _safe_convert
    client_utils.json_schema_to_python_type = _safe_json_schema_to_python_type

    # 同步到已 import 的 gradio.blocks 引用
    try:
        import gradio.blocks as blocks_mod

        if hasattr(blocks_mod, "client_utils"):
            blocks_mod.client_utils.get_type = _safe_get_type
            blocks_mod.client_utils._json_schema_to_python_type = _safe_convert
            blocks_mod.client_utils.json_schema_to_python_type = _safe_json_schema_to_python_type
    except Exception as e:
        print(f"[WARN] 无法同步 patch 到 gradio.blocks: {e}")

    print("[INFO] 已 patch gradio_client JSON schema 解析（兼容 additionalProperties:bool）")


def _patch_gradio_for_space() -> None:
    """
    魔乐 secure_launcher 会拦截用户 .launch()，再用原始 launch 启动。
    import 时打补丁：
    1) url_ok 恒为 True
    2) 修复 gradio_client schema 解析，避免首页 api_info 崩溃
    3) get_api_info 失败时降级为空信息，保证页面可打开
    """
    def _url_ok(_url: str) -> bool:
        return True

    try:
        import gradio.networking as networking

        networking.url_ok = _url_ok
    except Exception as e:
        print(f"[WARN] 无法 patch gradio.networking.url_ok: {e}")

    try:
        import gradio.blocks as blocks_mod

        if hasattr(blocks_mod, "networking"):
            blocks_mod.networking.url_ok = _url_ok
    except Exception as e:
        print(f"[WARN] 无法 patch gradio.blocks.networking.url_ok: {e}")

    _patch_gradio_client_schema()

    try:
        original_get_api_info = gr.Blocks.get_api_info

        def _safe_get_api_info(self, *args, **kwargs):
            try:
                return original_get_api_info(self, *args, **kwargs)
            except Exception as e:
                print(f"[WARN] get_api_info 失败，返回空 API 信息以保证页面可用: {e}")
                return {"named_endpoints": {}, "unnamed_endpoints": {}}

        gr.Blocks.get_api_info = _safe_get_api_info  # type: ignore[method-assign]
    except Exception as e:
        print(f"[WARN] 无法 patch Blocks.get_api_info: {e}")

    original_launch = gr.Blocks.launch

    def _safe_launch(self, *args, **kwargs):
        # 平台会恢复原始 launch；此包装仅在本地/未被拦截时生效
        kwargs["share"] = False
        try:
            return original_launch(self, *args, **kwargs)
        except ValueError as e:
            msg = str(e)
            if "localhost is not accessible" in msg or "shareable link" in msg:
                print(f"[WARN] 忽略 Gradio localhost 自检失败，保持服务运行: {e}")
                if kwargs.get("prevent_thread_lock"):
                    return self
                while True:
                    time.sleep(3600)
            raise

    gr.Blocks.launch = _safe_launch  # type: ignore[method-assign]


_prepare_space_env()
_patch_gradio_for_space()


def db_ready() -> bool:
    from core.vector_db import VectorDB
    return VectorDB().exists(DB_PATH)


def clear_retriever_cache() -> None:
    global _retriever
    _retriever = None


def get_retriever():
    global _retriever
    from core.retriever import Retriever
    from utils import get_active_embedding_model, get_embedding_model

    if not db_ready():
        return None
    if _retriever is None:
        try:
            active = get_active_embedding_model()
            print(f"[INFO] 预加载 Embedding 模型: {active}")
            get_embedding_model()
        except Exception as e:
            print(f"[ERROR] Embedding 预加载失败: {e}")
        _retriever = Retriever(db_path=DB_PATH)
    return _retriever


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "y"}


def _parse_preload_components(raw: str, strategy: str) -> tuple[bool, bool, bool]:
    text = (raw or "auto").strip().lower()
    if text in {"", "auto"}:
        return True, strategy == "hybrid_rerank", False

    parts = {p.strip() for p in text.split(",") if p.strip()}
    if "all" in parts:
        return True, True, True

    return "embedding" in parts, "rerank" in parts, "chat" in parts


def run_startup_preload() -> None:
    if not _env_flag("MODEL_PRELOAD_ON_STARTUP", default=False):
        print("[INFO] 启动预热已关闭（MODEL_PRELOAD_ON_STARTUP=false）")
        return

    preload_embedding, preload_rerank, preload_chat = _parse_preload_components(
        os.getenv("MODEL_PRELOAD_COMPONENTS", "auto"),
        RAG_STRATEGY,
    )
    print(
        "[INFO] 启动预热配置："
        f"embedding={preload_embedding}, "
        f"rerank={preload_rerank}, "
        f"chat={preload_chat}, "
        f"strategy={RAG_STRATEGY}"
    )
    if MODEL_BACKEND == "local_api":
        try:
            if preload_embedding:
                from utils import get_embedding_model

                get_embedding_model()
            if preload_rerank:
                from strategies.retrieval.rerank import get_reranker

                get_reranker()
            if preload_chat:
                from core.local_backend import load_local_chat_model

                load_local_chat_model()
            print("[INFO] 本机 local_api 后端预热完成。")
        except Exception as e:
            print(f"[WARN] 本机后端预热失败（服务继续启动）: {e}")
        return

    try:
        from core.openmind_loader import preload_models

        report = preload_models(
            preload_embedding=preload_embedding,
            preload_rerank=preload_rerank,
            preload_chat=preload_chat,
        )
        for name, item in report.get("models", {}).items():
            if item.get("ok"):
                print(
                    f"[INFO] 预热成功 {name}: "
                    f"model={item.get('model')} "
                    f"device={item.get('device')} "
                    f"elapsed={item.get('elapsed_ms')}ms"
                )
            else:
                print(
                    f"[WARN] 预热失败 {name}: "
                    f"model={item.get('model')} "
                    f"error={item.get('error')} "
                    f"elapsed={item.get('elapsed_ms')}ms"
                )
        print(
            f"[INFO] 启动预热完成: success={report.get('success')} "
            f"elapsed={report.get('elapsed_ms')}ms"
        )
    except Exception as e:
        print(f"[WARN] 启动预热执行失败（服务继续启动）: {e}")


def render_score_chart(results: list[dict], title: str = "") -> str:
    """用 HTML 条形图替代 gr.Plot，规避 Plotly schema 兼容问题。"""
    if not results:
        return "_无检索结果_"
    max_score = max((float(r["score"]) for r in results), default=1.0) or 1.0
    rows = []
    for r in results:
        fname = html.escape(str(r["metadata"].get("file", "?")))
        score = float(r["score"])
        width = max(4, int(round(score / max_score * 100)))
        rows.append(
            f"<div style='margin:6px 0'>"
            f"<div style='font-size:12px;margin-bottom:2px'>{fname} "
            f"<b>{score:.3f}</b></div>"
            f"<div style='background:#e5e7eb;border-radius:4px;height:10px'>"
            f"<div style='width:{width}%;background:#3B82F6;height:10px;"
            f"border-radius:4px'></div></div></div>"
        )
    heading = f"<div style='font-weight:600;margin-bottom:8px'>{html.escape(title)}</div>" if title else ""
    return heading + "".join(rows)


def format_retrieval_details(results: list[dict]) -> str:
    if not results:
        return "暂无检索结果"
    lines = []
    for i, r in enumerate(results, 1):
        fname = r["metadata"].get("file", "?")
        lines.append(f"**{i}. {fname}** — 分数 {r['score']:.4f}")
        chunk = r["chunk"][:200].replace("\n", " ")
        lines.append(f"> {chunk}...")
        lines.append("")
    return "\n".join(lines)


def _normalize_display_scores(results: list[dict]) -> list[float]:
    """将单个策略的结果分数缩放到 [0, 1]，仅用于 UI 展示。"""
    scores = [float(r.get("score", 0.0)) for r in results]
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if abs(high - low) < 1e-9:
        return [1.0] * len(scores)
    return [(score - low) / (high - low) for score in scores]


def format_compare_details(comparison: dict[str, list[dict]]) -> str:
    if not comparison:
        return "暂无对比结果"

    lines: list[str] = []
    for strategy, results in comparison.items():
        lines.append(f"## 策略：{strategy}")
        if not results:
            lines.append("- 无结果")
            lines.append("")
            continue
        for i, (result, display_score) in enumerate(
            zip(results, _normalize_display_scores(results)), 1
        ):
            fname = result["metadata"].get("file", "?")
            chunk = result.get("chunk", "").replace("\n", " ")[:140]
            lines.append(f"- Top{i}: `{fname}` · 归一化展示分数 `{display_score:.4f}`")
            lines.append(f"  - 摘要：{chunk}...")
        lines.append("")
    lines.append("> 展示分数仅反映同一策略内的相对排序，不能跨策略比较。")
    return "\n".join(lines)


def render_compare_chart(comparison: dict[str, list[dict]], title: str = "检索策略对比") -> str:
    if not comparison:
        return "_暂无对比结果_"

    blocks: list[str] = []
    for strategy, results in comparison.items():
        rows: list[str] = []
        if not results:
            rows.append("<div style='color:#6b7280;font-size:12px'>无检索结果</div>")
        for idx, (result, display_score) in enumerate(
            zip(results, _normalize_display_scores(results)), 1
        ):
            file_name = html.escape(str(result["metadata"].get("file", "?")))
            width = max(4, int(round(display_score * 100)))
            rows.append(
                f"<div style='margin:6px 0'>"
                f"<div style='font-size:12px;margin-bottom:2px'>Top{idx} · {file_name} "
                f"<b>{display_score:.3f}</b></div>"
                f"<div style='background:#e5e7eb;border-radius:4px;height:10px'>"
                f"<div style='width:{width}%;background:#10B981;height:10px;border-radius:4px'></div>"
                f"</div></div>"
            )
        blocks.append(
            "<div style='border:1px solid #e5e7eb;border-radius:8px;padding:10px;margin:8px 0'>"
            f"<div style='font-weight:600;margin-bottom:6px'>{html.escape(strategy)}</div>"
            + "".join(rows)
            + "</div>"
        )
    return (
        f"<div style='font-weight:600;margin-bottom:8px'>{html.escape(title)}</div>"
        "<div style='font-size:12px;color:#6b7280;margin-bottom:8px'>"
        "分数已按各策略的 Top-K 独立归一化，仅用于展示相对排序。"
        "</div>"
        + "".join(blocks)
    )


def summarize_compare(
    comparison: dict[str, list[dict]],
    expected_sources: list[str] | None = None,
) -> str:
    if not comparison:
        return "暂无对比结果"

    lines: list[str] = ["### 召回结果对比"]
    file_sets: dict[str, set[str]] = {}
    for strategy, results in comparison.items():
        file_sets[strategy] = {
            str(result["metadata"].get("file", "?"))
            for result in results
        }
        top_source = results[0]["metadata"].get("file", "无") if results else "无"
        lines.append(
            f"- `{strategy}`：召回 {len(results)} 个片段，"
            f"覆盖 {len(file_sets[strategy])} 个来源，Top1 来源：`{top_source}`"
        )

    if expected_sources:
        from evaluation.evaluator import score_retrieval

        lines.append("\n### Benchmark 指标")
        metrics_by_strategy = {
            strategy: score_retrieval(results, expected_sources)
            for strategy, results in comparison.items()
        }
        for strategy, metrics in metrics_by_strategy.items():
            lines.append(
                f"- `{strategy}`：Recall@K={metrics['recall_at_k']:.4f}，"
                f"MRR={metrics['mrr']:.4f}，首个命中排序={metrics['hit_rank']}"
            )

        best_key = max(
            (
                (metrics["recall_at_k"], metrics["mrr"])
                for metrics in metrics_by_strategy.values()
            ),
            default=(0.0, 0.0),
        )
        leaders = [
            strategy
            for strategy, metrics in metrics_by_strategy.items()
            if (metrics["recall_at_k"], metrics["mrr"]) == best_key
        ]
        lines.append(
            f"**Benchmark 指标最优：`{', '.join(leaders)}`**"
            f"（Recall@K={best_key[0]:.4f}，MRR={best_key[1]:.4f}）"
        )

    strategies = list(file_sets.keys())
    if len(strategies) >= 2:
        lines.append("\n### 文档重合度")
        for i in range(len(strategies)):
            for j in range(i + 1, len(strategies)):
                a, b = strategies[i], strategies[j]
                union = file_sets[a] | file_sets[b]
                inter = file_sets[a] & file_sets[b]
                ratio = (len(inter) / len(union)) if union else 0.0
                lines.append(f"- `{a}` vs `{b}`：重合 {len(inter)}/{len(union)}（{ratio:.1%}）")

    if expected_sources:
        lines.append("\n> 本次查询匹配 benchmark 标注，指标只反映该单个样本。")
    else:
        lines.append(
            "\n> 当前查询未匹配 benchmark 标注，无法计算 Recall@K 或 MRR；"
            "请在「评估看板」基于 benchmark 运行全量策略评估。"
        )
    return "\n".join(lines)


def run_compare(query: str, top_k: int):
    if not query or not query.strip():
        return "请输入要对比的查询问题", "_暂无可视化结果_", "暂无详细结果"
    if not db_ready():
        return "向量库不存在，请先在「建库管理」页面建库。", "_暂无可视化结果_", "暂无详细结果"

    retriever = get_retriever()
    if retriever is None:
        return "检索器初始化失败，请检查向量库。", "_暂无可视化结果_", "暂无详细结果"

    try:
        comparison = retriever.compare(query.strip(), top_k=int(top_k), strategies=STRATEGIES)
    except Exception as e:
        return f"执行对比失败：{e}", "_暂无可视化结果_", "暂无详细结果"

    try:
        from evaluation.evaluator import load_benchmark

        normalized_query = query.strip().casefold()
        benchmark_item = next(
            (
                item
                for item in load_benchmark()
                if str(item.get("question", "")).strip().casefold() == normalized_query
            ),
            None,
        )
        expected_sources = benchmark_item.get("expected_sources", []) if benchmark_item else None
    except Exception:
        expected_sources = None

    summary = summarize_compare(comparison, expected_sources=expected_sources)
    chart = render_compare_chart(comparison, title=f"Query: {query.strip()}")
    details = format_compare_details(comparison)
    return summary, chart, details


def _render_eval_metric_bar(
    value: float,
    max_value: float,
    color: str,
    value_fmt: str = "{:.4f}",
) -> str:
    width = 0
    if max_value > 0:
        width = max(4, int(round(value / max_value * 100)))
    return (
        "<div style='background:#e5e7eb;border-radius:4px;height:10px'>"
        f"<div style='width:{width}%;background:{color};height:10px;border-radius:4px'></div>"
        "</div>"
        f"<div style='font-size:12px;color:#111827;margin-top:2px'>{value_fmt.format(value)}</div>"
    )


def render_eval_dashboard(results: dict[str, dict]) -> tuple[str, str, str]:
    if not results:
        return "_暂无评估指标_", "_暂无指标对比_", "_暂无延迟对比_"

    recall_max = max((float(v.get("recall_at_k", 0.0)) for v in results.values()), default=1.0) or 1.0
    mrr_max = max((float(v.get("mrr", 0.0)) for v in results.values()), default=1.0) or 1.0
    kw_max = max((float(v.get("keyword_hit_at_k", 0.0)) for v in results.values()), default=1.0) or 1.0
    latency_max = max((float(v.get("avg_latency_ms", 0.0)) for v in results.values()), default=1.0) or 1.0

    cards: list[str] = []
    metric_rows: list[str] = []
    latency_rows: list[str] = []
    for strategy, data in results.items():
        recall = float(data.get("recall_at_k", 0.0))
        mrr = float(data.get("mrr", 0.0))
        keyword_hit = float(data.get("keyword_hit_at_k", 0.0))
        latency = float(data.get("avg_latency_ms", 0.0))
        num_questions = int(data.get("num_questions", 0))

        cards.append(
            "<div style='border:1px solid #e5e7eb;border-radius:8px;padding:10px;margin:8px 0'>"
            f"<div style='font-weight:600;margin-bottom:6px'>{html.escape(strategy)}</div>"
            f"<div style='font-size:13px'>Recall@K: <b>{recall:.4f}</b></div>"
            f"<div style='font-size:13px'>MRR: <b>{mrr:.4f}</b></div>"
            f"<div style='font-size:13px'>KeywordHit@K: <b>{keyword_hit:.4f}</b></div>"
            f"<div style='font-size:13px'>平均延迟: <b>{latency:.1f} ms</b></div>"
            f"<div style='font-size:12px;color:#6b7280'>样本数: {num_questions}</div>"
            "</div>"
        )

        metric_rows.append(
            "<div style='border:1px solid #e5e7eb;border-radius:8px;padding:10px;margin:8px 0'>"
            f"<div style='font-weight:600;margin-bottom:8px'>{html.escape(strategy)}</div>"
            "<div style='font-size:12px;margin-bottom:2px'>Recall@K</div>"
            + _render_eval_metric_bar(recall, recall_max, "#3B82F6")
            + "<div style='font-size:12px;margin:6px 0 2px'>MRR</div>"
            + _render_eval_metric_bar(mrr, mrr_max, "#10B981")
            + "<div style='font-size:12px;margin:6px 0 2px'>KeywordHit@K</div>"
            + _render_eval_metric_bar(keyword_hit, kw_max, "#F59E0B")
            + "</div>"
        )

        latency_rows.append(
            "<div style='border:1px solid #e5e7eb;border-radius:8px;padding:10px;margin:8px 0'>"
            f"<div style='font-weight:600;margin-bottom:8px'>{html.escape(strategy)}</div>"
            "<div style='font-size:12px;margin-bottom:2px'>平均延迟 (ms)</div>"
            + _render_eval_metric_bar(latency, latency_max, "#8B5CF6", value_fmt="{:.1f}")
            + "</div>"
        )

    return (
        "".join(cards),
        "".join(metric_rows),
        "".join(latency_rows),
    )


def format_eval_details(results: dict[str, dict]) -> str:
    if not results:
        return "暂无评估明细"

    lines: list[str] = []
    for strategy, data in results.items():
        lines.append(f"## 策略：{strategy}")
        lines.append(
            f"- Recall@K: `{float(data.get('recall_at_k', 0.0)):.4f}`"
            f"，MRR: `{float(data.get('mrr', 0.0)):.4f}`"
            f"，KeywordHit@K: `{float(data.get('keyword_hit_at_k', 0.0)):.4f}`"
            f"，平均延迟: `{float(data.get('avg_latency_ms', 0.0)):.1f} ms`"
        )
        details = data.get("details", [])
        misses = [d for d in details if float(d.get("recall", 0.0)) < 1.0][:5]
        if misses:
            lines.append("- 召回失败样例（最多 5 条）：")
            for item in misses:
                lines.append(
                    f"  - `{item.get('id', '?')}`：{item.get('question', '')} "
                    f"(命中排序={item.get('hit_rank')}, Top1={item.get('top_source')})"
                )
        else:
            lines.append("- 当前样本全部命中预期来源")
        lines.append("")
    return "\n".join(lines)


def summarize_eval_metrics(results: dict[str, dict]) -> str:
    """用基准集 Recall@K 和 MRR 得出策略对比结论。"""
    if not results:
        return "暂无评估指标"

    lines = ["### 基准集指标对比"]
    for label, key in (("Recall@K", "recall_at_k"), ("MRR", "mrr")):
        values = {name: float(data.get(key, 0.0)) for name, data in results.items()}
        best = max(values.values(), default=0.0)
        leaders = [name for name, value in values.items() if abs(value - best) < 1e-9]
        lines.append(f"- {label}：最高 `{', '.join(leaders)}`（{best:.4f}）")
    return "\n".join(lines)


def _filter_eval_results(results: dict[str, dict], selected: list[str] | None) -> dict[str, dict]:
    if not selected:
        return results
    return {k: v for k, v in results.items() if k in selected}


def run_eval_panel(strategies: list[str] | None, top_k: int):
    if not db_ready():
        return (
            "向量库不存在，请先在「建库管理」页面建库。",
            "_暂无评估指标_",
            "_暂无指标对比_",
            "_暂无延迟对比_",
            "暂无评估明细",
        )
    try:
        from evaluation.evaluator import run_evaluation

        selected = tuple(strategies) if strategies else STRATEGIES
        results = run_evaluation(strategies=selected, top_k=int(top_k))
    except Exception as e:
        return (
            f"评估执行失败：{e}",
            "_暂无评估指标_",
            "_暂无指标对比_",
            "_暂无延迟对比_",
            "暂无评估明细",
        )

    cards_html, metric_html, latency_html = render_eval_dashboard(results)
    details_md = format_eval_details(results)
    return (
        "评估完成，结果已写入 `evaluation/results/latest.json`。\n\n"
        + summarize_eval_metrics(results),
        cards_html,
        metric_html,
        latency_html,
        details_md,
    )


def load_eval_panel(strategies: list[str] | None):
    try:
        from evaluation.report import load_latest_results

        loaded = load_latest_results()
        if not loaded:
            return (
                "未找到历史评估结果，请先点击“运行评估”。",
                "_暂无评估指标_",
                "_暂无指标对比_",
                "_暂无延迟对比_",
                "暂无评估明细",
            )
        filtered = _filter_eval_results(loaded, strategies)
        cards_html, metric_html, latency_html = render_eval_dashboard(filtered)
        details_md = format_eval_details(filtered)
        return (
            "已加载 `evaluation/results/latest.json`。\n\n" + summarize_eval_metrics(filtered),
            cards_html,
            metric_html,
            latency_html,
            details_md,
        )
    except Exception as e:
        return (
            f"加载评估结果失败：{e}",
            "_暂无评估指标_",
            "_暂无指标对比_",
            "_暂无延迟对比_",
            "暂无评估明细",
        )


def chat_respond(
    message: str,
    history: ChatHistory | None,
    strategy: str,
    top_k: int,
    show_sources: bool,
):
    history = list(history or [])

    if not message or not message.strip():
        return history, render_score_chart([], ""), "请输入问题"

    if not db_ready():
        warn = "向量库不存在，请先在「建库管理」页面建库。"
        history = history + [[message, warn]]
        return history, render_score_chart([], ""), warn

    retriever = get_retriever()
    if retriever is None:
        err = "检索器初始化失败，请检查向量库。"
        history = history + [[message, err]]
        return history, render_score_chart([], ""), err

    try:
        from core.qa_engine import answer

        result = answer(
            message.strip(),
            retriever,
            top_k=int(top_k),
            strategy=strategy,
            show_sources=show_sources,
        )
    except Exception as e:
        if MODEL_BACKEND == "local_api":
            hint = (
                "常见原因：Hugging Face 模型下载或加载失败，或 DeepSeek API 配置无效。\n"
                "请确认网络可访问 Hugging Face，并检查 `LLM_API_KEY`、`LLM_BASE_URL` 和 "
                "`HF_EMBEDDING_MODEL`。"
            )
        else:
            hint = (
                "常见原因：openmind 模型加载失败，或模型与 transformers 版本不匹配。\n"
                "建议：使用默认组合 `AI-Research/Qwen2.5-7B-Instruct` + `BAAI/bge-m3` + "
                "`BAAI/bge-reranker-v2-m3`；并确认 `OPENMIND_FRAMEWORK=pt` / "
                "`OPENMIND_DEVICE=npu:0`。"
            )
        result = {
            "answer": f"**处理失败**：{e}\n\n{hint}",
            "results": [],
        }

    history = history + [[message, result["answer"]]]
    chart = render_score_chart(result["results"], f"策略: {strategy}")
    details = format_retrieval_details(result["results"])
    return history, chart, details


def list_data_files() -> str:
    samples_dir = Path(DATA_PATH) / "samples"
    upload_dir = Path(UPLOAD_DIR)
    files: list[Path] = []
    if samples_dir.exists():
        files.extend(f for f in samples_dir.rglob("*") if f.is_file())
    if upload_dir.exists():
        files.extend(f for f in upload_dir.rglob("*") if f.is_file())
    if not files:
        return f"数据目录为空。请将文件放入 `{DATA_PATH}` 或通过「上传入库」上传。"
    lines = [f"- `{f.relative_to(DATA_PATH)}`" for f in sorted(files)]
    return f"**数据文件 ({len(files)} 个)**\n\n" + "\n".join(lines)


def get_db_stats() -> str:
    if not db_ready():
        return "向量库尚未建立"
    from core.vector_db import VectorDB

    db = VectorDB.load(DB_PATH)
    type_counts: dict[str, int] = {}
    for m in db.metadata:
        t = m.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    counts = ", ".join(f"{k}: {v}" for k, v in sorted(type_counts.items()))
    return f"**已入库片段数**：{len(db.chunks)}\n\n**类型分布**：{counts}"


def run_index(chunk_strategy: str, multimodal: str, force_rebuild: bool):
    os.environ["CHUNK_STRATEGY"] = chunk_strategy
    os.environ["MULTIMODAL_MODE"] = multimodal
    clear_retriever_cache()

    if (
        multimodal == "caption"
        and os.getenv("CAPTION_BACKEND", "local") == "api"
        and not os.getenv("DEEPSEEK_API_KEY")
    ):
        return "未设置 DEEPSEEK_API_KEY，Caption API 建库不可用。", list_data_files(), get_db_stats()

    try:
        from core.indexer import build_index

        build_index(
            DATA_PATH, DB_PATH,
            force_rebuild=force_rebuild,
            chunk_strategy=chunk_strategy,
            multimodal_mode=multimodal,
        )
        msg = "建库完成！"
        if multimodal == "caption":
            msg += "（Caption 模式已调用 Vision API 生成图片描述）"
        return msg, list_data_files(), get_db_stats()
    except Exception as e:
        return f"建库失败：{e}", list_data_files(), get_db_stats()


def run_upload_index(
    files: list[str] | str | None,
    chunk_strategy: str,
    multimodal: str,
    force_rebuild: bool,
):
    if files is None:
        return "请先选择要上传的文件", list_data_files(), get_db_stats()
    if isinstance(files, str):
        files = [files]

    result = run_upload_and_index(
        files,
        chunk_strategy=chunk_strategy,
        multimodal_mode=multimodal,
        force_rebuild=force_rebuild,
        clear_retriever_cache=clear_retriever_cache,
    )
    status = result["message"]
    if result["ok"]:
        status += f"\n\n库内片段总数：{result['chunk_count']}"
    return status, list_data_files(), get_db_stats()


def download_models():
    try:
        from utils import (
            embed_texts,
            get_configured_embedding_model,
            reset_embedding_cache,
        )

        reset_embedding_cache()
        vec = embed_texts(["embedding health check"], batch_size=1)
        return (
            f"✅ Embedding 已就绪\n"
            f"- model: `{get_configured_embedding_model()}`\n"
            f"- backend: `{MODEL_BACKEND}`\n"
            f"- dim: {vec.shape[-1] if vec.size else 0}"
        )
    except Exception as e:
        if MODEL_BACKEND == "local_api":
            hint = (
                "请确认已安装 requirements.txt 中的 sentence-transformers，"
                f"且可访问 Hugging Face；HF_EMBEDDING_MODEL={HF_EMBEDDING_MODEL}。"
            )
        else:
            hint = (
                "请确认已安装 openmind，且：\n"
                "- `OPENMIND_FRAMEWORK=pt`\n"
                "- `OPENMIND_DEVICE=npu:0`"
            )
        return (
            f"❌ Embedding 探测失败: {e}\n\n{hint}"
        )


def get_api_warn() -> str:
    """返回首页顶部需要展示的配置提醒。"""
    if MODEL_BACKEND == "local_api" and not LLM_API_KEY:
        return "⚠️ `MODEL_BACKEND=local_api` 但未设置 `LLM_API_KEY`，问答 Chat API 不可用。"
    if CAPTION_BACKEND == "api" and not DEEPSEEK_API_KEY:
        return "⚠️ `CAPTION_BACKEND=api` 但未设置 `DEEPSEEK_API_KEY`，图片 Caption 建库不可用。"
    return ""


def build_ui() -> gr.Blocks:
    mm_index = ["off", "caption"].index(MULTIMODAL_MODE) if MULTIMODAL_MODE in ("off", "caption") else 1
    chunk_index = 0 if CHUNK_STRATEGY == "fixed" else 1
    api_warn = get_api_warn()


    with gr.Blocks(title="RAG 实践", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 📚 RAG 实践")
        if api_warn:
            gr.Markdown(api_warn)

        with gr.Tabs():
            with gr.Tab("问答对话"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 设置")
                        chat_strategy = gr.Dropdown(STRATEGIES, value=STRATEGIES[0], label="检索策略")
                        chat_top_k = gr.Slider(1, 10, value=TOP_K, step=1, label="Top-K")
                        chat_show_sources = gr.Checkbox(label="显示来源", value=True)
                    with gr.Column(scale=2):
                        # 不用 type="messages"：部分空间环境的 gradio_client
                        # 解析 messages schema 会因 additionalProperties:true 崩溃
                        chatbot = gr.Chatbot(label="对话", height=480)
                        chat_input = gr.Textbox(
                            label="问题",
                            placeholder="输入你的问题...",
                            lines=2,
                        )
                        chat_submit = gr.Button("发送", variant="primary")
                    with gr.Column(scale=1):
                        gr.Markdown("### 本次检索")
                        chat_chart = gr.HTML(label="检索分数")
                        chat_details = gr.Markdown()

                chat_submit.click(
                    chat_respond,
                    inputs=[chat_input, chatbot, chat_strategy, chat_top_k, chat_show_sources],
                    outputs=[chatbot, chat_chart, chat_details],
                ).then(lambda: "", outputs=chat_input)

                chat_input.submit(
                    chat_respond,
                    inputs=[chat_input, chatbot, chat_strategy, chat_top_k, chat_show_sources],
                    outputs=[chatbot, chat_chart, chat_details],
                ).then(lambda: "", outputs=chat_input)

            with gr.Tab("建库管理"):
                gr.Markdown(f"数据目录: `{DATA_PATH}` · 上传目录: `{UPLOAD_DIR}`")
                with gr.Row():
                    index_chunk = gr.Dropdown(["fixed", "paragraph"], value=["fixed", "paragraph"][chunk_index], label="分块策略")
                    index_mm = gr.Dropdown(["off", "caption"], value=["off", "caption"][mm_index], label="多模态模式")
                index_rebuild = gr.Checkbox(label="强制重建（清空已有库）", value=False)
                index_files = gr.Markdown(value=list_data_files())
                index_stats = gr.Markdown(value=get_db_stats())
                index_btn = gr.Button("开始建库", variant="primary")
                index_status = gr.Markdown()

                gr.Markdown("---")
                gr.Markdown("### 上传入库")
                gr.Markdown(
                    "支持 PDF、DOCX、图片（png/jpg/jpeg/webp/gif/bmp），"
                    "保存至 `data/uploads/` 并自动建库"
                )
                upload_files = gr.File(
                    label="选择文件",
                    file_count="multiple",
                )
                upload_btn = gr.Button("上传并建库", variant="primary")
                upload_status = gr.Markdown()

                gr.Markdown("---")
                gr.Markdown("### Embedding 探测")
                download_btn = gr.Button("探测 Embedding 服务")
                download_status = gr.Markdown()

                index_btn.click(
                    run_index,
                    inputs=[index_chunk, index_mm, index_rebuild],
                    outputs=[index_status, index_files, index_stats],
                )
                upload_btn.click(
                    run_upload_index,
                    inputs=[upload_files, index_chunk, index_mm, index_rebuild],
                    outputs=[upload_status, index_files, index_stats],
                )
                download_btn.click(download_models, outputs=download_status)

            with gr.Tab("检索对比"):
                gr.Markdown(
                    "同一问题下对比不同检索策略的 Top-K 召回结果与来源重合度。"
                    "分数会按各策略独立归一化，仅用于展示策略内排序；"
                    "若问题与 benchmark 完全匹配，会额外显示该样本的 Recall@K 与 MRR；"
                    "全量指标请在「评估看板」查看。"
                )
                with gr.Row():
                    compare_query = gr.Textbox(
                        label="对比问题",
                        placeholder="例如：多模态 RAG 中 hybrid_rerank 的优势是什么？",
                        lines=2,
                    )
                    compare_top_k = gr.Slider(1, 10, value=TOP_K, step=1, label="Top-K")
                compare_btn = gr.Button("开始对比", variant="primary")
                with gr.Row():
                    with gr.Column(scale=1):
                        compare_summary = gr.Markdown(value="暂无对比结果")
                    with gr.Column(scale=2):
                        compare_chart = gr.HTML(value="_暂无可视化结果_")
                compare_details = gr.Markdown(value="暂无详细结果")

                compare_btn.click(
                    run_compare,
                    inputs=[compare_query, compare_top_k],
                    outputs=[compare_summary, compare_chart, compare_details],
                )
                compare_query.submit(
                    run_compare,
                    inputs=[compare_query, compare_top_k],
                    outputs=[compare_summary, compare_chart, compare_details],
                )

            with gr.Tab("评估看板"):
                gr.Markdown("运行评估并可视化展示 Recall@K、MRR、KeywordHit@K 与延迟指标。")
                with gr.Row():
                    eval_strategies = gr.CheckboxGroup(
                        choices=list(STRATEGIES),
                        value=list(STRATEGIES),
                        label="评估策略",
                    )
                    eval_top_k = gr.Slider(1, 10, value=TOP_K, step=1, label="Top-K")
                with gr.Row():
                    eval_run_btn = gr.Button("运行评估", variant="primary")
                    eval_load_btn = gr.Button("加载最近结果")
                eval_status = gr.Markdown(value="点击“运行评估”或“加载最近结果”。")
                with gr.Row():
                    eval_cards = gr.HTML(value="_暂无评估指标_")
                    eval_metric_chart = gr.HTML(value="_暂无指标对比_")
                    eval_latency_chart = gr.HTML(value="_暂无延迟对比_")
                eval_details = gr.Markdown(value="暂无评估明细")

                eval_run_btn.click(
                    run_eval_panel,
                    inputs=[eval_strategies, eval_top_k],
                    outputs=[eval_status, eval_cards, eval_metric_chart, eval_latency_chart, eval_details],
                )
                eval_load_btn.click(
                    load_eval_panel,
                    inputs=[eval_strategies],
                    outputs=[eval_status, eval_cards, eval_metric_chart, eval_latency_chart, eval_details],
                )

    return demo


# 模块级导出：魔乐 secure_launcher 会 import 后直接 app.launch(...)
demo = build_ui()
app = demo


def main():
    run_startup_preload()

    # 魔乐空间需要对外监听；本地可用 GRADIO_SERVER_NAME=127.0.0.1 覆盖
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    base_port = int(os.getenv("GRADIO_SERVER_PORT", os.getenv("PORT", "7860")))
    # 空间环境固定端口；本地 127.0.0.1 时可尝试备用端口
    ports = [base_port] if server_name != "127.0.0.1" else [base_port, 7861, 7862]

    last_err: Exception | None = None
    for port in ports:
        try:
            launch_kwargs = {
                "server_name": server_name,
                "server_port": port,
                "show_error": True,
                "share": False,
            }
            # Gradio 5 才有 ssr_mode；空间常用 4.x，按需传入
            try:
                demo.launch(**launch_kwargs, ssr_mode=False)
            except TypeError:
                demo.launch(**launch_kwargs)
            return
        except OSError as e:
            last_err = e
            print(f"[WARN] 端口 {port} 不可用: {e}")
        except Exception as e:
            last_err = e
            if "502" in str(e) and port != ports[-1]:
                print(f"[WARN] 端口 {port} 启动自检失败，尝试下一端口...")
                continue
            raise
    if last_err:
        raise last_err


if __name__ == "__main__":
    main()
