import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# 兼容魔乐空间常见 protobuf 冲突（须在 import openmind 前生效）
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("OPENMIND_FRAMEWORK", "pt")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_MINDSPORE", "0")

# ========== 模型后端 ==========
# openmind: 魔乐空间的 OpenMind + NPU 本地推理
# local_api: 本机 DeepSeek/OpenAI 兼容 Chat API + Hugging Face 本地 Embedding/Rerank
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "openmind").strip().lower()
VALID_MODEL_BACKENDS = frozenset({"openmind", "local_api"})

# ========== 问答 / Embedding / Rerank（魔乐 openmind 官方加载，PyTorch + NPU）==========
# 默认组合适配 openmind0.9/1.0 + transformers<=4.45.2（见 modelers.cn/models）
CHAT_MODEL = os.getenv("CHAT_MODEL", "AI-Research/Qwen2.5-7B-Instruct")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "4"))
OPENMIND_DEVICE = os.getenv("OPENMIND_DEVICE", "npu:0")
OPENMIND_FRAMEWORK = os.getenv("OPENMIND_FRAMEWORK", "pt")  # 固定 PyTorch

# ========== 本机 Chat API（OpenAI 兼容）==========
# 未设置 LLM_API_KEY 时兼容使用已有 DEEPSEEK_API_KEY。
LLM_API_KEY = os.getenv("LLM_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))
LLM_BASE_URL = os.getenv("LLM_BASE_URL", os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"))
LLM_API_MODEL = os.getenv("LLM_API_MODEL", "deepseek-chat")

# ========== Hugging Face 本地 Embedding / Rerank（MODEL_BACKEND=local_api）==========
# 默认使用国内镜像；如需 Hugging Face 官方源，可在 .env 中覆盖为 https://huggingface.co。
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com").strip().rstrip("/")
os.environ["HF_ENDPOINT"] = HF_ENDPOINT
HF_EMBEDDING_MODEL = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-m3")
HF_RERANK_MODEL = os.getenv("HF_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
HF_DEVICE = os.getenv("HF_DEVICE", "auto").strip().lower()  # auto | cpu | cuda
HF_CACHE_DIR = os.getenv("HF_CACHE_DIR", "").strip()

# ========== DeepSeek API（Caption 可选）==========
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
VISION_MODEL = os.getenv("VISION_MODEL", "deepseek-chat")
VISION_UNSUPPORTED_MODELS = frozenset({"deepseek-chat", "deepseek-reasoner"})
CAPTION_BACKEND = os.getenv("CAPTION_BACKEND", "auto")  # auto | api | local

# ========== 文档分块 ==========
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "fixed")  # fixed | paragraph

# ========== 检索 ==========
TOP_K = 3
RAG_STRATEGY = os.getenv("RAG_STRATEGY", "baseline")  # baseline | hybrid | hybrid_rerank
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.6"))
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "20"))

# ========== 多模态 ==========
MULTIMODAL_MODE = os.getenv("MULTIMODAL_MODE", "caption")  # off | caption

# ========== 路径 ==========
DB_PATH = "./vector_db"
DATA_PATH = "./data"
UPLOAD_DIR = os.path.join(DATA_PATH, "uploads")
MODELS_DIR = os.getenv("MODELS_DIR", "./models")

# ========== 文件类型 ==========
TEXT_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
PDF_EXTENSIONS = {".pdf"}
DOCX_EXTENSIONS = {".docx"}

# ========== 评估 ==========
BENCHMARK_PATH = "./evaluation/benchmark.json"
EVAL_RESULTS_DIR = "./evaluation/results"


def require_api_key() -> str:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError(
            "未设置 DEEPSEEK_API_KEY。请复制 .env.example 为 .env 并填入密钥，"
            "或设置环境变量 DEEPSEEK_API_KEY。"
        )
    return DEEPSEEK_API_KEY


def validate_model_backend() -> None:
    if MODEL_BACKEND not in VALID_MODEL_BACKENDS:
        choices = ", ".join(sorted(VALID_MODEL_BACKENDS))
        raise RuntimeError(f"MODEL_BACKEND 必须是以下之一：{choices}；当前值：{MODEL_BACKEND!r}")
    if HF_DEVICE not in {"auto", "cpu", "cuda"}:
        raise RuntimeError("HF_DEVICE 必须是 auto、cpu 或 cuda。")


def require_llm_api_key() -> str:
    if not LLM_API_KEY:
        raise RuntimeError(
            "未设置 LLM_API_KEY。请复制 .env.example 为 .env 并填写 DeepSeek/OpenAI 兼容 API 密钥。"
        )
    return LLM_API_KEY


def chat_model_supports_vision() -> bool:
    """openmind 本地问答当前以文本为主；图片走 caption/OCR。"""
    return False


def get_project_root() -> Path:
    return Path(__file__).resolve().parent
