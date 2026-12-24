"""Embedding 加载、后端分发与余弦相似度。"""
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    DB_PATH,
    EMBED_BATCH_SIZE,
    EMBEDDING_MODEL,
    HF_EMBEDDING_MODEL,
    MODEL_BACKEND,
    validate_model_backend,
)

_model = None
_loaded_model_name: str | None = None
_loaded_backend: str | None = None
_model_lock = threading.Lock()
_META_PATH = Path(DB_PATH) / "meta.json"


def _read_db_meta() -> dict:
    if _META_PATH.exists():
        with open(_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_db_embedding_meta(model_name: str, extra: dict | None = None) -> None:
    meta = _read_db_meta()
    meta["embedding_model"] = model_name
    if extra:
        meta.update(extra)
    _META_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def get_active_embedding_model() -> str:
    return _read_db_meta().get("embedding_model", get_configured_embedding_model())


def get_configured_embedding_model() -> str:
    return HF_EMBEDDING_MODEL if MODEL_BACKEND == "local_api" else EMBEDDING_MODEL


def get_active_embedding_backend() -> str:
    return _read_db_meta().get("embedding_backend", MODEL_BACKEND)


def get_loaded_embedding_model_name() -> str | None:
    return _loaded_model_name


def reset_embedding_cache() -> None:
    global _model, _loaded_model_name, _loaded_backend
    _model = None
    _loaded_model_name = None
    _loaded_backend = None


def get_embedding_model() -> Any:
    global _model, _loaded_model_name, _loaded_backend
    validate_model_backend()

    target = get_active_embedding_model()
    db_backend = get_active_embedding_backend()
    if db_backend != MODEL_BACKEND:
        raise RuntimeError(
            "向量库由不同模型后端创建 "
            f"（当前={MODEL_BACKEND}，向量库={db_backend}）。请启用“强制重建”重新建库。"
        )
    if _model is not None and _loaded_model_name == target and _loaded_backend == MODEL_BACKEND:
        return _model

    with _model_lock:
        # 双重检查，避免并发首次请求重复加载
        target = get_active_embedding_model()
        db_backend = get_active_embedding_backend()
        if db_backend != MODEL_BACKEND:
            raise RuntimeError(
                "向量库由不同模型后端创建 "
                f"（当前={MODEL_BACKEND}，向量库={db_backend}）。请启用“强制重建”重新建库。"
            )
        if _model is not None and _loaded_model_name == target and _loaded_backend == MODEL_BACKEND:
            return _model

        try:
            print(f"[INFO] 加载 Embedding 模型: {target}（backend={MODEL_BACKEND}）")
            if MODEL_BACKEND == "local_api":
                from core.local_backend import load_hf_embedder

                _model = load_hf_embedder(target)
            else:
                from core.openmind_loader import load_openmind_embedder

                _model = load_openmind_embedder(target)
            _loaded_model_name = target
            _loaded_backend = MODEL_BACKEND
            return _model
        except Exception as e:
            if MODEL_BACKEND == "local_api":
                raise RuntimeError(
                    f"Hugging Face Embedding 模型加载失败: {e}\n"
                    f"请确认网络可访问 Hugging Face，HF_EMBEDDING_MODEL={HF_EMBEDDING_MODEL}，"
                    "并执行 pip install -r requirements.txt。"
                ) from e
            err = str(e)
            hint = (
                "请确认已安装 openmind，且设置：\n"
                "  OPENMIND_FRAMEWORK=pt\n"
                "  OPENMIND_DEVICE=npu:0\n"
                f"  EMBEDDING_MODEL={EMBEDDING_MODEL}\n"
                "  推荐默认：BAAI/bge-m3（见 https://modelers.cn/models）"
            )
            if "Descriptors cannot be created directly" in err or "protobuf" in err.lower():
                hint = (
                    "这是 protobuf 版本冲突。请任选其一：\n"
                    "1. 环境变量：PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python\n"
                    "2. 降级：pip install 'protobuf>=3.20,<4'\n"
                    "然后重启进程再试。"
                )
            elif "experimental mode" in err.lower() or "yaml_name_or_path" in err.lower():
                hint = (
                    "openmind AutoTokenizer 误入 experimental 模式。\n"
                    "请确认基础环境为 PyTorch+openmind，且 OPENMIND_FRAMEWORK=pt；\n"
                    "并确认已安装 transformers。"
                )
            raise RuntimeError(f"Embedding 模型加载失败: {e}\n{hint}") from e


def embed_texts(texts: list[str], batch_size: int | None = None) -> np.ndarray:
    model = get_embedding_model()
    return model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=batch_size or EMBED_BATCH_SIZE,
    )


def embed_query(query: str) -> np.ndarray:
    return embed_texts([query], batch_size=1)[0]


def cosine_similarity_matrix(query_vec: np.ndarray, db_vecs: np.ndarray) -> np.ndarray:
    return db_vecs @ query_vec
