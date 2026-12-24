"""问答引擎（OpenMind 本地模型或 OpenAI 兼容 Chat API）。"""
from config import CHAT_MODEL, MODEL_BACKEND, MULTIMODAL_MODE, validate_model_backend
from core.retriever import Retriever


def _describe_image_for_llm(meta: dict, chunk: str) -> str:
    return meta.get("caption") or chunk


def answer(
    query: str,
    retriever: Retriever,
    top_k: int = 3,
    show_sources: bool = True,
    strategy: str | None = None,
    use_vision: bool | None = None,
    user_image: tuple[bytes, str] | None = None,
) -> dict:
    try:
        results = retriever.search(query, top_k=top_k, strategy=strategy)
    except Exception as e:
        return {"answer": f"[ERROR] 检索失败: {e}", "results": []}

    if not results:
        return {"answer": "向量库为空，请先使用 index 命令建库。", "results": []}

    wants_vision = use_vision if use_vision is not None else MULTIMODAL_MODE != "off"
    text_contexts = []

    for r in results:
        src = r["metadata"].get("file", "未知来源")
        if r["metadata"].get("type") == "image":
            caption = _describe_image_for_llm(r["metadata"], r["chunk"])
            text_contexts.append(f"【图片来源: {src}】\n{caption}")
        else:
            text_contexts.append(f"【来源: {src}】\n{r['chunk']}")

    system_prompt = (
        "你是一个专业的知识库问答助手。请根据以下检索到的上下文内容回答用户问题。\n"
        "回答要准确、简洁、有条理。如果上下文不足以回答，请说明。\n"
        "不要编造上下文中没有的信息。"
    )
    context_text = "\n\n---\n\n".join(text_contexts)
    user_text = f"以下是相关上下文：\n\n{context_text}\n\n---\n\n用户问题：{query}"
    if user_image and wants_vision:
        user_text += "\n\n（用户上传了图片；当前问答以文本为主，请结合检索到的图片描述作答）"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]

    try:
        validate_model_backend()
        if MODEL_BACKEND == "local_api":
            from core.local_backend import load_local_chat_model

            chat = load_local_chat_model()
        else:
            from core.openmind_loader import load_openmind_chat_model

            chat = load_openmind_chat_model(CHAT_MODEL)
        answer_text = chat.generate(messages, max_new_tokens=1500, temperature=0.3)
    except Exception as e:
        if MODEL_BACKEND == "local_api":
            hint = (
                "请确认 LLM_API_KEY、LLM_BASE_URL 与 LLM_API_MODEL 配置正确，"
                "并检查本机网络是否可访问 API 服务。"
            )
        else:
            hint = "请确认已安装 openmind，且 OPENMIND_FRAMEWORK=pt、OPENMIND_DEVICE=npu:0。"
        return {
            "answer": (
                f"[ERROR] 问答模型调用失败: {e}\n"
                + hint
            ),
            "results": results,
        }

    if show_sources:
        sources = []
        for r in results:
            src = r["metadata"].get("file", r["metadata"].get("source", "?"))
            sources.append(f"  · {src} (相似度: {r['score']:.4f})")
        answer_text += "\n\n📚 **参考来源**:\n" + "\n".join(sources)

    return {"answer": answer_text, "results": results}
