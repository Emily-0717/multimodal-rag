"""图片描述：优先 Vision API，DeepSeek 不支持时自动回退本地 OCR。"""
import base64
from pathlib import Path

from openai import OpenAI

from config import (
    CAPTION_BACKEND,
    DEEPSEEK_BASE_URL,
    VISION_MODEL,
    VISION_UNSUPPORTED_MODELS,
    require_api_key,
)

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=require_api_key(), base_url=DEEPSEEK_BASE_URL)
    return _client


def _image_to_base64(path: str) -> tuple[str, str]:
    suffix = Path(path).suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return data, mime


def vision_api_supported(model: str | None = None) -> bool:
    """当前 Vision 模型是否支持 OpenAI 多模态 image_url 格式。"""
    return (model or VISION_MODEL) not in VISION_UNSUPPORTED_MODELS


def caption_backend_label() -> str:
    """建库日志用：当前 Caption 实际使用的后端名称。"""
    if CAPTION_BACKEND == "local":
        return "本地 OCR"
    if CAPTION_BACKEND == "api":
        return "Vision API"
    return "本地 OCR" if not vision_api_supported() else "Vision API"


def _generate_api_caption(image_path: str) -> str:
    b64, mime = _image_to_base64(image_path)
    client = _get_client()
    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "请用中文详细描述这张图片的内容，包括文字、图表、架构组件等，"
                            "便于后续文本检索。只输出描述，不要多余解释。",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/{mime};base64,{b64}"},
                },
            ],
        }],
        max_tokens=500,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def generate_caption(image_path: str) -> str:
    """生成中文图片描述，供文本向量索引使用。"""
    if CAPTION_BACKEND == "local":
        from multimodal.local_caption import generate_local_caption

        return generate_local_caption(image_path)

    if CAPTION_BACKEND == "auto" and not vision_api_supported():
        from multimodal.local_caption import generate_local_caption

        return generate_local_caption(image_path)

    try:
        return _generate_api_caption(image_path)
    except Exception as e:
        if CAPTION_BACKEND == "api":
            raise
        from multimodal.local_caption import generate_local_caption

        print(f"  [INFO] Vision API 不可用，改用本地 OCR: {e}")
        return generate_local_caption(image_path)
