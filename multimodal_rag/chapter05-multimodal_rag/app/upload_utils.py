"""上传文件入库（框架无关，供 Gradio 等前端复用）。"""
import os
from pathlib import Path

from config import DATA_PATH, DB_PATH, UPLOAD_DIR

ALLOWED_UPLOAD_TYPES = ["pdf", "docx", "png", "jpg", "jpeg", "webp", "gif", "bmp"]


def save_uploaded_paths(file_paths: list[str | Path]) -> list[Path]:
    """将上传的临时文件复制到 data/uploads/。"""
    upload_dir = Path(UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    allowed = {f".{ext}" for ext in ALLOWED_UPLOAD_TYPES}
    saved: list[Path] = []
    for fp in file_paths:
        src = Path(fp)
        if not src.is_file():
            continue
        if src.suffix.lower() not in allowed:
            continue
        dest = upload_dir / src.name
        dest.write_bytes(src.read_bytes())
        saved.append(dest)
    return saved


def run_upload_and_index(
    file_paths: list[str | Path],
    chunk_strategy: str,
    multimodal_mode: str,
    force_rebuild: bool,
    clear_retriever_cache,
) -> dict:
    """
    保存上传文件并建库。
    返回 {"ok": bool, "message": str, "saved": list[str], "chunk_count": int}
    """
    from core.indexer import build_index

    os.environ["MULTIMODAL_MODE"] = multimodal_mode

    saved_paths = save_uploaded_paths(file_paths)
    if not saved_paths:
        return {
            "ok": False,
            "message": "没有有效的上传文件",
            "saved": [],
            "chunk_count": 0,
        }

    refresh_sources = {str(p) for p in saved_paths}

    try:
        db = build_index(
            DATA_PATH,
            DB_PATH,
            force_rebuild=force_rebuild,
            chunk_strategy=chunk_strategy,
            multimodal_mode=multimodal_mode,
            refresh_sources=None if force_rebuild else refresh_sources,
        )
        clear_retriever_cache()
        chunk_count = len(db.chunks) if db else 0
        names = ", ".join(p.name for p in saved_paths)
        return {
            "ok": True,
            "message": f"已入库 {len(saved_paths)} 个文件：{names}",
            "saved": [str(p) for p in saved_paths],
            "chunk_count": chunk_count,
        }
    except Exception as e:
        return {
            "ok": False,
            "message": f"建库失败：{e}",
            "saved": [str(p) for p in saved_paths],
            "chunk_count": 0,
        }
