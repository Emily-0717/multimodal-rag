"""魔乐社区 OpenMind 模型加载（PyTorch + NPU）。

目标环境示例：
  openeuler-python3.10-cann8.0.rc3.beta1-pytorch2.1.0-openmind1.0.0

流程：
1. openmind_hub.snapshot_download 下载到本地
2. 从本地目录加载 tokenizer / model（framework=pt）
3. tokenizer 优先 openmind，失败则回退 transformers
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import MODELS_DIR, get_project_root


def _apply_framework_env() -> None:
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    os.environ["OPENMIND_FRAMEWORK"] = "pt"
    os.environ["USE_TORCH"] = "1"
    os.environ["USE_MINDSPORE"] = "0"
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")


def _resolve_device() -> str:
    preferred = os.getenv("OPENMIND_DEVICE", "npu:0").strip() or "npu:0"
    return preferred


def _torch_device(device: str):
    import torch

    # 优先启用 torch_npu（华为 Ascend）
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass

    if device.startswith("npu"):
        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device(device)
        print("[WARN] torch.npu 不可用，回退 CPU。请确认基础环境含 torch_npu。")
        return torch.device("cpu")
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    return torch.device("cpu")


def _cache_root() -> Path:
    root = Path(os.getenv("OPENMIND_CACHE_DIR", str(Path(MODELS_DIR) / ".openmind")))
    if not root.is_absolute():
        root = get_project_root() / root
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _is_local_model_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "config.json").exists()
        or (path / "tokenizer_config.json").exists()
        or any(path.glob("*.safetensors"))
        or any(path.glob("*.bin"))
        or any(path.glob("*.ckpt"))
    )


def resolve_or_download_model(model_name: str) -> str:
    """优先本地目录；否则用 openmind_hub 下载魔乐社区模型。"""
    direct = Path(model_name).expanduser()
    if _is_local_model_dir(direct):
        return str(direct.resolve())

    short = model_name.split("/")[-1]
    for candidate in (
        Path(MODELS_DIR) / model_name,
        Path(MODELS_DIR) / short,
        get_project_root() / "models" / model_name,
        get_project_root() / "models" / short,
    ):
        if _is_local_model_dir(candidate):
            print(f"[INFO] 使用本地模型目录: {candidate}")
            return str(candidate.resolve())

    cache_dir = _cache_root()
    print(f"[INFO] 通过 openmind_hub 下载: {model_name}")
    try:
        from openmind_hub import snapshot_download
    except ImportError:
        try:
            from openmind_hub.utils import snapshot_download
        except ImportError as e:
            raise RuntimeError(
                "未安装 openmind_hub。请确认基础环境包含 openmind/openmind_hub。"
            ) from e

    last_err: Exception | None = None
    for kwargs in (
        {"repo_id": model_name, "cache_dir": str(cache_dir)},
        {"repo_id": model_name},
        {"model_id": model_name, "cache_dir": str(cache_dir)},
    ):
        try:
            local_dir = snapshot_download(**kwargs)
            path = Path(local_dir).resolve()
            if path.is_dir():
                print(f"[INFO] 模型已下载到: {path}")
                return str(path)
        except TypeError as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue

    try:
        local_dir = snapshot_download(model_name, cache_dir=str(cache_dir))
        path = Path(local_dir).resolve()
        if path.is_dir():
            print(f"[INFO] 模型已下载到: {path}")
            return str(path)
    except Exception as e:
        last_err = e

    raise RuntimeError(f"openmind_hub 下载失败: {last_err}")


def _from_pretrained(cls, model_ref: str, **kwargs):
    try:
        return cls.from_pretrained(model_ref, framework="pt", trust_remote_code=True, **kwargs)
    except TypeError:
        return cls.from_pretrained(model_ref, trust_remote_code=True, **kwargs)


def _load_tokenizer(local_path: str):
    errors: list[str] = []
    _apply_framework_env()

    try:
        from openmind import AutoTokenizer as OmTokenizer

        tok = _from_pretrained(OmTokenizer, local_path)
        print("[INFO] Tokenizer: openmind.AutoTokenizer")
        return tok
    except Exception as e:
        errors.append(f"openmind.AutoTokenizer: {e}")

    try:
        from transformers import AutoTokenizer as HfTokenizer

        tok = HfTokenizer.from_pretrained(local_path, trust_remote_code=True)
        print("[INFO] Tokenizer: transformers.AutoTokenizer")
        return tok
    except Exception as e:
        errors.append(f"transformers.AutoTokenizer: {e}")

    raise RuntimeError("Tokenizer 加载失败。\n" + "\n".join(f"- {x}" for x in errors))


def _load_openmind_model(model_cls_names: tuple[str, ...], local_path: str, device):
    import torch

    _apply_framework_env()
    import openmind as om

    dtype = torch.bfloat16 if str(device) != "cpu" else torch.float32
    last_err: Exception | None = None
    for name in model_cls_names:
        if not hasattr(om, name):
            continue
        cls = getattr(om, name)
        try:
            try:
                model = _from_pretrained(cls, local_path, torch_dtype=dtype)
            except TypeError:
                model = _from_pretrained(cls, local_path)
            model = model.to(device)
            model.eval()
            print(f"[INFO] Model: openmind.{name}")
            return model
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"openmind 模型加载失败: {last_err}")


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    if hasattr(x, "asnumpy"):
        return x.asnumpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _mean_pool(last_hidden, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden * mask, dim=1)
    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / denom


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return arr / norms


def _extract_embeddings(outputs: Any, attention_mask) -> Any:
    import torch.nn.functional as F

    if hasattr(outputs, "sentence_embeddings"):
        emb = outputs.sentence_embeddings
    elif isinstance(outputs, dict):
        if "sentence_embeddings" in outputs:
            emb = outputs["sentence_embeddings"]
        elif outputs.get("pooler_output") is not None:
            emb = outputs["pooler_output"]
        elif "last_hidden_state" in outputs:
            emb = _mean_pool(outputs["last_hidden_state"], attention_mask)
        else:
            raise RuntimeError("无法从模型输出中提取 embedding")
    elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        emb = outputs.pooler_output
    elif hasattr(outputs, "last_hidden_state"):
        emb = _mean_pool(outputs.last_hidden_state, attention_mask)
    elif isinstance(outputs, (tuple, list)) and outputs:
        first = outputs[0]
        emb = _mean_pool(first, attention_mask) if getattr(first, "dim", lambda: 0)() == 3 else first
    else:
        raise RuntimeError("无法从模型输出中提取 embedding")

    if hasattr(emb, "dim"):
        emb = F.normalize(emb, p=2, dim=1)
    return emb


def _extract_scores(outputs: Any) -> np.ndarray:
    if hasattr(outputs, "logits"):
        logits = outputs.logits
    elif isinstance(outputs, dict) and "logits" in outputs:
        logits = outputs["logits"]
    elif isinstance(outputs, (tuple, list)) and outputs:
        logits = outputs[0]
    else:
        raise RuntimeError("无法从 reranker 输出中提取 logits")
    arr = _to_numpy(logits)
    if arr.ndim == 2 and arr.shape[-1] > 1:
        arr = arr[:, -1]
    return arr.reshape(-1).astype("float32")


class OpenMindEmbedder:
    def __init__(self, model_name: str, max_length: int = 2048):
        device_name = _resolve_device()
        device = _torch_device(device_name)
        print(f"[INFO] OpenMind 加载 Embedding: {model_name} (pt, {device})")
        _apply_framework_env()

        local_path = resolve_or_download_model(model_name)
        self.device = device
        self.max_length = max_length
        self.tokenizer = _load_tokenizer(local_path)
        self.model = _load_openmind_model(("AutoModel",), local_path, device)
        print(f"[INFO] Embedding 已就绪: {model_name}")

    def encode(
        self,
        texts: str | list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        batch_size: int = 4,
        **_: Any,
    ) -> np.ndarray:
        import torch

        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, 0), dtype="float32")

        all_embeddings: list[np.ndarray] = []
        bs = max(1, batch_size)
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                batch = texts[i:i + bs]
                features = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                features = {k: v.to(self.device) for k, v in features.items()}
                outputs = self.model(**features)
                emb = _extract_embeddings(outputs, features["attention_mask"])
                arr = _to_numpy(emb).astype("float32")
                if normalize_embeddings and not hasattr(emb, "dim"):
                    arr = _l2_normalize_np(arr)
                all_embeddings.append(arr)
        return np.concatenate(all_embeddings, axis=0).astype("float32")


class OpenMindReranker:
    def __init__(self, model_name: str, max_length: int = 1024):
        device_name = _resolve_device()
        device = _torch_device(device_name)
        print(f"[INFO] OpenMind 加载 Reranker: {model_name} (pt, {device})")
        _apply_framework_env()

        local_path = resolve_or_download_model(model_name)
        self.device = device
        self.max_length = max_length
        self.tokenizer = _load_tokenizer(local_path)
        self.model = _load_openmind_model(
            ("AutoModelForSequenceClassification", "AutoModel"),
            local_path,
            device,
        )
        print(f"[INFO] Reranker 已就绪: {model_name}")

    def predict(self, pairs: list[list[str]], batch_size: int = 8, **_: Any) -> np.ndarray:
        import torch

        if not pairs:
            return np.array([], dtype="float32")

        all_scores: list[np.ndarray] = []
        bs = max(1, batch_size)
        with torch.no_grad():
            for i in range(0, len(pairs), bs):
                batch_pairs = pairs[i:i + bs]
                features = self.tokenizer(
                    [p[0] for p in batch_pairs],
                    [p[1] for p in batch_pairs],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                features = {k: v.to(self.device) for k, v in features.items()}
                outputs = self.model(**features)
                all_scores.append(_extract_scores(outputs))
        return np.concatenate(all_scores, axis=0).astype("float32")


class OpenMindChatModel:
    def __init__(self, model_name: str, max_new_tokens: int = 1500):
        device_name = _resolve_device()
        device = _torch_device(device_name)
        print(f"[INFO] OpenMind 加载问答模型: {model_name} (pt, {device})")
        _apply_framework_env()

        local_path = resolve_or_download_model(model_name)
        self.device = device
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.tokenizer = _load_tokenizer(local_path)
        self.model = _load_openmind_model(("AutoModelForCausalLM",), local_path, device)
        print(f"[INFO] 问答模型已就绪: {model_name}")

    @staticmethod
    def _flatten_content(content: Any) -> str:
        if isinstance(content, list):
            return "\n".join(
                str(i.get("text", ""))
                for i in content
                if isinstance(i, dict) and i.get("type") == "text"
            )
        return str(content)

    def _build_prompt(self, messages: list[dict]) -> str:
        plain = [
            {"role": m.get("role", "user"), "content": self._flatten_content(m.get("content", ""))}
            for m in messages
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    plain, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        parts = [f"{m['role']}: {m['content']}" for m in plain]
        parts.append("assistant:")
        return "\n".join(parts)

    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int | None = None,
        temperature: float = 0.3,
    ) -> str:
        import torch

        prompt = self._build_prompt(messages)
        max_tokens = max_new_tokens or self.max_new_tokens

        if hasattr(self.model, "chat") and callable(getattr(self.model, "chat")):
            try:
                history = []
                question = ""
                for m in messages:
                    role = m.get("role")
                    content = self._flatten_content(m.get("content", ""))
                    if role == "user":
                        question = content
                    elif role == "assistant" and question:
                        history.append({"role": "user", "content": question})
                        history.append({"role": "bot", "content": content})
                        question = ""
                out = self.model.chat(
                    self.tokenizer,
                    question=question or prompt,
                    history=history,
                    stream=False,
                )
                if isinstance(out, (list, tuple)):
                    return str(out[0]).strip()
                return str(out).strip()
            except Exception as e:
                print(f"[WARN] model.chat 失败，回退 generate: {e}")

        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            try:
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=float(max(temperature, 1e-5)),
                )
            except TypeError:
                output_ids = self.model.generate(**inputs, max_length=max_tokens)

        input_len = inputs["input_ids"].shape[-1]
        gen_ids = output_ids[0][input_len:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


_chat_model: OpenMindChatModel | None = None
_chat_model_name: str | None = None


def load_openmind_chat_model(model_name: str) -> OpenMindChatModel:
    global _chat_model, _chat_model_name
    if _chat_model is not None and _chat_model_name == model_name:
        return _chat_model
    max_tokens = int(os.getenv("CHAT_MAX_NEW_TOKENS", "1500"))
    _chat_model = OpenMindChatModel(model_name=model_name, max_new_tokens=max_tokens)
    _chat_model_name = model_name
    return _chat_model


def load_openmind_embedder(model_name: str) -> OpenMindEmbedder:
    return OpenMindEmbedder(
        model_name=model_name,
        max_length=int(os.getenv("EMBED_MAX_LENGTH", "2048")),
    )


def load_openmind_reranker(model_name: str) -> OpenMindReranker:
    return OpenMindReranker(
        model_name=model_name,
        max_length=int(os.getenv("RERANK_MAX_LENGTH", "1024")),
    )


def preload_models(
    *,
    preload_embedding: bool = True,
    preload_rerank: bool = False,
    preload_chat: bool = False,
    embedding_model: str | None = None,
    rerank_model: str | None = None,
    chat_model: str | None = None,
) -> dict[str, Any]:
    """按需预热模型，复用现有单例缓存并返回结构化结果。"""
    from config import CHAT_MODEL, EMBEDDING_MODEL, RERANK_MODEL

    report: dict[str, Any] = {
        "success": True,
        "elapsed_ms": 0.0,
        "models": {},
    }
    started_at = time.perf_counter()

    if preload_embedding:
        step_started = time.perf_counter()
        try:
            from utils import get_embedding_model

            model = get_embedding_model() if embedding_model is None else load_openmind_embedder(embedding_model)
            report["models"]["embedding"] = {
                "ok": True,
                "model": embedding_model or EMBEDDING_MODEL,
                "device": str(getattr(model, "device", "unknown")),
                "elapsed_ms": round((time.perf_counter() - step_started) * 1000, 1),
            }
        except Exception as e:
            report["success"] = False
            report["models"]["embedding"] = {
                "ok": False,
                "model": embedding_model or EMBEDDING_MODEL,
                "error": str(e),
                "elapsed_ms": round((time.perf_counter() - step_started) * 1000, 1),
            }

    if preload_rerank:
        step_started = time.perf_counter()
        try:
            if rerank_model is None:
                from strategies.retrieval.rerank import get_reranker

                model = get_reranker()
            else:
                model = load_openmind_reranker(rerank_model)
            if model is None:
                raise RuntimeError("Rerank 未就绪（策略层回退到 Embedding 轻量重排）")
            report["models"]["rerank"] = {
                "ok": True,
                "model": rerank_model or RERANK_MODEL,
                "device": str(getattr(model, "device", "unknown")),
                "elapsed_ms": round((time.perf_counter() - step_started) * 1000, 1),
            }
        except Exception as e:
            report["success"] = False
            report["models"]["rerank"] = {
                "ok": False,
                "model": rerank_model or RERANK_MODEL,
                "error": str(e),
                "elapsed_ms": round((time.perf_counter() - step_started) * 1000, 1),
            }

    if preload_chat:
        step_started = time.perf_counter()
        try:
            model = load_openmind_chat_model(chat_model or CHAT_MODEL)
            report["models"]["chat"] = {
                "ok": True,
                "model": chat_model or CHAT_MODEL,
                "device": str(getattr(model, "device", "unknown")),
                "elapsed_ms": round((time.perf_counter() - step_started) * 1000, 1),
            }
        except Exception as e:
            report["success"] = False
            report["models"]["chat"] = {
                "ok": False,
                "model": chat_model or CHAT_MODEL,
                "error": str(e),
                "elapsed_ms": round((time.perf_counter() - step_started) * 1000, 1),
            }

    report["elapsed_ms"] = round((time.perf_counter() - started_at) * 1000, 1)
    return report
