"""本机运行后端：OpenAI 兼容 Chat API 与 Hugging Face 检索模型。"""
from __future__ import annotations

from typing import Any

import numpy as np

from config import (
    HF_CACHE_DIR,
    HF_DEVICE,
    HF_EMBEDDING_MODEL,
    HF_RERANK_MODEL,
    LLM_API_MODEL,
    LLM_BASE_URL,
    require_llm_api_key,
    validate_model_backend,
)


def resolve_hf_device() -> str:
    """将 auto 解析为 CUDA（若可用），否则使用 CPU。"""
    validate_model_backend()
    if HF_DEVICE != "auto":
        if HF_DEVICE == "cuda":
            try:
                import torch
            except ImportError as e:
                raise RuntimeError("HF_DEVICE=cuda 需要安装 PyTorch。") from e
            if not torch.cuda.is_available():
                raise RuntimeError("HF_DEVICE=cuda，但当前 PyTorch 未检测到可用 CUDA 设备。")
        return HF_DEVICE

    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _cache_kwargs() -> dict[str, str]:
    return {"cache_folder": HF_CACHE_DIR} if HF_CACHE_DIR else {}


class OpenAICompatibleChat:
    """适配现有 OpenMindChatModel.generate() 调用约定。"""

    def __init__(self) -> None:
        validate_model_backend()
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("未安装 openai，请执行 pip install -r requirements.txt。") from e
        self._client = OpenAI(api_key=require_llm_api_key(), base_url=LLM_BASE_URL)

    def generate(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 1500,
        temperature: float = 0.3,
    ) -> str:
        try:
            response = self._client.chat.completions.create(
                model=LLM_API_MODEL,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
        except Exception as e:
            raise RuntimeError(
                f"Chat API 调用失败（base_url={LLM_BASE_URL}, model={LLM_API_MODEL}）：{e}"
            ) from e
        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise RuntimeError("Chat API 未返回有效文本内容。")
        return content


class HuggingFaceEmbedder:
    """提供与 OpenMind Embedder 一致的 encode 接口。"""

    def __init__(self, model_name: str = HF_EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError(
                "未安装 sentence-transformers，请执行 pip install -r requirements.txt。"
            ) from e
        self.model_name = model_name
        self.device = resolve_hf_device()
        self._model = SentenceTransformer(
            model_name,
            device=self.device,
            trust_remote_code=True,
            **_cache_kwargs(),
        )

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray:
        return np.asarray(
            self._model.encode(
                texts,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
                batch_size=batch_size,
            )
        )


class HuggingFaceReranker:
    """提供与 OpenMind Reranker 一致的 predict 接口。"""

    def __init__(self, model_name: str = HF_RERANK_MODEL) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise RuntimeError(
                "未安装 sentence-transformers，请执行 pip install -r requirements.txt。"
            ) from e
        self.model_name = model_name
        self.device = resolve_hf_device()
        self._model = CrossEncoder(
            model_name,
            device=self.device,
            trust_remote_code=True,
            **_cache_kwargs(),
        )

    def predict(self, pairs: list[list[str]]) -> np.ndarray:
        return np.asarray(self._model.predict(pairs)).reshape(-1)


def load_local_chat_model() -> OpenAICompatibleChat:
    return OpenAICompatibleChat()


def load_hf_embedder(model_name: str = HF_EMBEDDING_MODEL) -> HuggingFaceEmbedder:
    return HuggingFaceEmbedder(model_name)


def load_hf_reranker(model_name: str = HF_RERANK_MODEL) -> HuggingFaceReranker:
    return HuggingFaceReranker(model_name)
