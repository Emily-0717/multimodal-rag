"""
main.py —— 命令行入口
"""
import os
import sys

from config import DATA_PATH, DB_PATH, TOP_K


def _parse_flags(args: list[str]) -> dict[str, str | bool]:
    """解析 --key value / --flag 参数（不含位置参数）。"""
    flags: dict[str, str | bool] = {}
    i = 0
    while i < len(args):
        token = args[i]
        if token in ("--rebuild", "-r"):
            flags["rebuild"] = True
            i += 1
        elif token.startswith("--"):
            key = token.lstrip("-")
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                flags[key] = args[i + 1]
                i += 2
            else:
                flags[key] = True
                i += 1
        else:
            i += 1
    return flags


def _parse_query_and_flags(args: list[str]) -> tuple[str, dict[str, str | bool]]:
    """从参数列表解析 query 文本与 --key value 标志。"""
    flags: dict[str, str | bool] = {}
    query_parts: list[str] = []
    i = 0
    while i < len(args):
        token = args[i]
        if token.startswith("--"):
            key = token.lstrip("-")
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                flags[key] = args[i + 1]
                i += 2
            else:
                flags[key] = True
                i += 1
        else:
            query_parts.append(token)
            i += 1
    return " ".join(query_parts), flags


def cmd_index(rebuild: bool = False, chunk_strategy: str | None = None,
              multimodal: str | None = None):
    if multimodal is not None:
        os.environ["MULTIMODAL_MODE"] = multimodal
    if chunk_strategy is not None:
        os.environ["CHUNK_STRATEGY"] = chunk_strategy

    from core.indexer import build_index
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"[INFO] 已创建 {DATA_PATH} 目录，请将文件放入后重新运行 index")
        return
    build_index(DATA_PATH, DB_PATH, force_rebuild=rebuild,
                chunk_strategy=chunk_strategy, multimodal_mode=multimodal)


def cmd_search(query: str, top_k: int = TOP_K, strategy: str | None = None):
    from core.retriever import Retriever
    from core.vector_db import VectorDB
    if not VectorDB().exists(DB_PATH):
        print("[ERROR] 向量库不存在，请先运行: python main.py index")
        return
    retriever = Retriever(db_path=DB_PATH)
    results = retriever.search(query, top_k=top_k, strategy=strategy)
    strat_label = strategy or retriever.strategy
    print(f"\n🔍 检索结果（策略={strat_label}, Top {top_k}）：\n")
    print(retriever.format_results(results))


def cmd_compare(query: str, top_k: int = TOP_K):
    from core.retriever import Retriever
    from core.vector_db import VectorDB
    if not VectorDB().exists(DB_PATH):
        print("[ERROR] 向量库不存在，请先运行: python main.py index")
        return
    retriever = Retriever(db_path=DB_PATH)
    comparison = retriever.compare(query, top_k=top_k)

    print(f"\n📊 检索策略对比：{query}\n")
    for strategy, results in comparison.items():
        print(f"── {strategy} " + "─" * (50 - len(strategy)))
        print(retriever.format_results(results))
        print()


def cmd_qa(query: str, strategy: str | None = None):
    from core.qa_engine import answer
    from core.retriever import Retriever
    from core.vector_db import VectorDB
    if not VectorDB().exists(DB_PATH):
        print("[ERROR] 向量库不存在，请先运行: python main.py index")
        return
    retriever = Retriever(db_path=DB_PATH)
    print(f"\n💬 问题：{query}\n")
    print("⏳ 正在生成回答...\n")
    result = answer(query, retriever, strategy=strategy)
    print("=" * 60)
    print(result["answer"])
    print("=" * 60)


def cmd_chat(strategy: str | None = None):
    from core.qa_engine import answer
    from core.retriever import Retriever
    from core.vector_db import VectorDB
    if not VectorDB().exists(DB_PATH):
        print("[ERROR] 向量库不存在，请先运行: python main.py index")
        return
    retriever = Retriever(db_path=DB_PATH, strategy=strategy or "baseline")
    print("\n🤖 RAG 问答系统（输入 'quit' 或 'exit' 退出）\n")
    print("=" * 60)
    while True:
        try:
            query = input("\n❓ 请输入问题: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 再见！")
            break
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q", "退出"}:
            print("👋 再见！")
            break
        print("\n⏳ 正在检索并生成回答...\n")
        result = answer(query, retriever, strategy=strategy)
        print("─" * 60)
        print(result["answer"])
        print("─" * 60)


def cmd_eval(strategy: str | None = None):
    from evaluation.evaluator import run_evaluation
    from evaluation.report import print_comparison_table, save_comparison_csv
    from core.retriever import STRATEGIES

    strategies = (strategy,) if strategy else STRATEGIES
    results = run_evaluation(strategies=strategies)
    print_comparison_table(results)
    csv_path = save_comparison_csv(results)
    print(f"[INFO] 评估结果已保存至 evaluation/results/latest.json")
    print(f"[INFO] 对比 CSV 已保存至 {csv_path}")


def print_help():
    print("""
╔══════════════════════════════════════════════════════════════╗
║           RAG 教学实践系统  —  使用说明                        ║
╠══════════════════════════════════════════════════════════════╣
║  python main.py index                    建库（增量）         ║
║  python main.py index --rebuild          强制重建向量库       ║
║  python main.py index --chunk paragraph  按段落分块           ║
║  python main.py index --multimodal off   图片占位符模式       ║
║  python main.py search "问题"            仅检索               ║
║  python main.py compare "问题"           策略对比             ║
║  python main.py eval                     全策略评估           ║
║  python main.py qa "问题"                单次问答             ║
║  python main.py chat                     交互式问答           ║
║  python app.py                           可视化面板 (Gradio)  ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        print_help()
        sys.exit(0)

    cmd = args[0].lower()
    remaining = args[1:]

    if cmd == "index":
        flags = _parse_flags(remaining)
        multimodal = flags.get("multimodal")
        chunk = flags.get("chunk")
        cmd_index(
            rebuild=bool(flags.get("rebuild")),
            chunk_strategy=chunk if isinstance(chunk, str) else None,
            multimodal=multimodal if isinstance(multimodal, str) else None,
        )

    elif cmd == "search":
        query, flags = _parse_query_and_flags(remaining)
        if not query:
            print('[ERROR] 用法: python main.py search "查询内容" [--strategy baseline]')
            sys.exit(1)
        cmd_search(query, strategy=flags.get("strategy") if isinstance(flags.get("strategy"), str) else None)

    elif cmd == "compare":
        query, _ = _parse_query_and_flags(remaining)
        if not query:
            print('[ERROR] 用法: python main.py compare "查询内容"')
            sys.exit(1)
        cmd_compare(query)

    elif cmd == "eval":
        _, flags = _parse_query_and_flags(remaining)
        cmd_eval(strategy=flags.get("strategy") if isinstance(flags.get("strategy"), str) else None)

    elif cmd == "qa":
        query, flags = _parse_query_and_flags(remaining)
        if not query:
            print('[ERROR] 用法: python main.py qa "你的问题" [--strategy baseline]')
            sys.exit(1)
        cmd_qa(query, strategy=flags.get("strategy") if isinstance(flags.get("strategy"), str) else None)

    elif cmd == "chat":
        _, flags = _parse_query_and_flags(remaining)
        cmd_chat(strategy=flags.get("strategy") if isinstance(flags.get("strategy"), str) else None)

    elif cmd in {"help", "-h", "--help"}:
        print_help()

    else:
        print(f"[ERROR] 未知命令: {cmd}")
        print_help()
        sys.exit(1)
