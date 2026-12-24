"""探测当前后端的 Embedding、Rerank 与 Chat 加载。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from config import (
    CHAT_MODEL,
    HF_EMBEDDING_MODEL,
    HF_RERANK_MODEL,
    LLM_API_MODEL,
    MODEL_BACKEND,
)


def main():
    print(f"[INFO] MODEL_BACKEND={MODEL_BACKEND}")
    if MODEL_BACKEND == "local_api":
        print(f"[INFO] LLM_API_MODEL={LLM_API_MODEL}")
        print(f"[INFO] HF_EMBEDDING_MODEL={HF_EMBEDDING_MODEL}")
        print(f"[INFO] HF_RERANK_MODEL={HF_RERANK_MODEL}")
    else:
        print(f"[INFO] CHAT_MODEL={CHAT_MODEL}")

    from utils import embed_texts, reset_embedding_cache

    print("\n=== Embedding ===")
    reset_embedding_cache()
    vec = embed_texts(["embedding health check"], batch_size=1)
    print(f"[INFO] Embedding 正常，dim={vec.shape[-1] if vec.size else 0}")

    print("\n=== Rerank ===")
    try:
        from strategies.retrieval.rerank import get_reranker

        reranker = get_reranker()
        print("[INFO] Rerank 已就绪" if reranker else "[WARN] Rerank 不可用，将使用 Embedding 重排")
    except Exception as e:
        print(f"[WARN] Rerank 可选，加载失败不影响基线检索: {e}")

    print("\n=== Chat ===")
    try:
        if MODEL_BACKEND == "local_api":
            from core.local_backend import load_local_chat_model

            chat = load_local_chat_model()
        else:
            from core.openmind_loader import load_openmind_chat_model

            chat = load_openmind_chat_model(CHAT_MODEL)
        out = chat.generate(
            [{"role": "user", "content": "用一句话介绍你自己"}],
            max_new_tokens=64,
            temperature=0.3,
        )
        print(f"[INFO] Chat 正常: {out[:120]}")
    except Exception as e:
        print(f"[WARN] Chat 加载失败: {e}")

    print("\n[INFO] 完成。")


if __name__ == "__main__":
    main()
