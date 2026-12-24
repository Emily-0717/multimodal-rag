"""
core/indexer.py —— 建库模块
支持：文本、PDF、图片（off/caption 多模态模式）
"""
import os
from pathlib import Path

from config import (
    CHUNK_STRATEGY, DATA_PATH, DB_PATH, DOCX_EXTENSIONS, IMAGE_EXTENSIONS,
    MODEL_BACKEND, MULTIMODAL_MODE, PDF_EXTENSIONS, TEXT_EXTENSIONS,
)
from core.vector_db import VectorDB
from strategies.chunking import chunk_text
from utils import embed_texts


def extract_text_from_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text_from_pdf(path: str) -> str:
    try:
        import pypdf
        reader = pypdf.PdfReader(path)
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    except ImportError:
        print("[WARN] 未安装 pypdf，跳过 PDF 文件。pip install pypdf")
        return ""


def extract_text_from_docx(path: str) -> str:
    try:
        from docx import Document
        doc = Document(path)
        parts: list[str] = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    except ImportError:
        print("[WARN] 未安装 python-docx，跳过 DOCX 文件。pip install python-docx")
        return ""
    except Exception as e:
        print(f"[WARN] DOCX 解析失败 {path}: {e}")
        return ""


def _process_image(fpath: Path, rel: str, multimodal_mode: str) -> tuple[list[str], list[dict]]:
    chunks_text: list[str] = []
    metas_local: list[dict] = []

    if multimodal_mode == "off":
        print(f"  [图片] {fpath.name} (占位符模式)")
        placeholder = f"[图片文件: {fpath.name}，路径: {fpath}]"
        chunks_text.append(placeholder)
        metas_local.append({
            "source": rel, "type": "image", "image_path": str(fpath), "file": fpath.name,
        })
    else:
        from multimodal.vision_caption import caption_backend_label, generate_caption

        print(f"  [图片] {fpath.name} (Caption: {caption_backend_label()})")
        try:
            caption = generate_caption(str(fpath))
            chunks_text.append(caption)
            metas_local.append({
                "source": rel, "type": "image", "image_path": str(fpath),
                "file": fpath.name, "caption": caption,
            })
        except Exception as e:
            print(f"  [WARN] Vision Caption 失败: {e}，使用占位符")
            placeholder = f"[图片文件: {fpath.name}，路径: {fpath}]"
            chunks_text.append(placeholder)
            metas_local.append({
                "source": rel, "type": "image", "image_path": str(fpath), "file": fpath.name,
            })
    return chunks_text, metas_local


def build_index(data_dir: str = DATA_PATH, db_path: str = DB_PATH,
                force_rebuild: bool = False, chunk_strategy: str | None = None,
                multimodal_mode: str | None = None,
                refresh_sources: set[str] | None = None):
    strategy = chunk_strategy or os.getenv("CHUNK_STRATEGY", CHUNK_STRATEGY)
    mm_mode = (
        multimodal_mode
        if multimodal_mode is not None
        else os.getenv("MULTIMODAL_MODE", MULTIMODAL_MODE)
    )

    if not force_rebuild and VectorDB().exists(db_path):
        from utils import (
            get_active_embedding_backend,
            get_active_embedding_model,
            get_configured_embedding_model,
        )

        stored_backend = get_active_embedding_backend()
        stored_model = get_active_embedding_model()
        configured_model = get_configured_embedding_model()
        if stored_backend != MODEL_BACKEND or stored_model != configured_model:
            raise RuntimeError(
                "当前模型后端或 Embedding 模型与已有向量库不一致 "
                f"（向量库={stored_backend}/{stored_model}，当前={MODEL_BACKEND}/{configured_model}）。"
                "请勾选“强制重建”后再建库，避免混合不同向量空间。"
            )
        db = VectorDB.load(db_path)
        if refresh_sources:
            removed = db.remove_sources(refresh_sources)
            if removed:
                print(f"[INFO] 已移除 {removed} 个旧片段（准备重新索引上传文件）")
                bm25_cache = os.path.join(db_path, "bm25_cache.json")
                if os.path.exists(bm25_cache):
                    os.remove(bm25_cache)
        existing_sources = {m["source"] for m in db.metadata}
    else:
        db = VectorDB()
        existing_sources = set()
        if force_rebuild and os.path.exists(db_path):
            VectorDB.clear_storage(db_path)
            for name in ("bm25_cache.json", "meta.json"):
                fp = os.path.join(db_path, name)
                if os.path.exists(fp):
                    os.remove(fp)
            from utils import reset_embedding_cache
            reset_embedding_cache()

    files = list(Path(data_dir).rglob("*"))
    supported = [
        f for f in files
        if f.is_file() and not f.name.endswith(".caption.txt")
    ]

    if not supported:
        print(f"[WARN] {data_dir} 目录下没有找到文件")
        return db

    print(f"\n[INFO] 找到 {len(supported)} 个文件，分块策略={strategy}，多模态={mm_mode}\n")

    all_new_chunks: list[str] = []
    all_new_metas: list[dict] = []

    for fpath in supported:
        suffix = fpath.suffix.lower()
        rel = str(fpath)

        if rel in existing_sources:
            print(f"  [跳过] 已入库: {fpath.name}")
            continue

        chunks_text: list[str] = []
        metas_local: list[dict] = []

        if suffix in TEXT_EXTENSIONS:
            print(f"  [文本] {fpath.name}")
            raw = extract_text_from_file(str(fpath))
            for i, c in enumerate(chunk_text(raw, strategy=strategy)):
                chunks_text.append(c)
                metas_local.append({
                    "source": rel, "type": "text", "chunk_id": i, "file": fpath.name,
                })

        elif suffix in PDF_EXTENSIONS:
            print(f"  [PDF ] {fpath.name}")
            raw = extract_text_from_pdf(str(fpath))
            for i, c in enumerate(chunk_text(raw, strategy=strategy)):
                chunks_text.append(c)
                metas_local.append({
                    "source": rel, "type": "pdf", "chunk_id": i, "file": fpath.name,
                })

        elif suffix in DOCX_EXTENSIONS:
            print(f"  [DOCX] {fpath.name}")
            raw = extract_text_from_docx(str(fpath))
            if not raw.strip():
                print(f"  [WARN] DOCX 无文本内容: {fpath.name}")
                continue
            for i, c in enumerate(chunk_text(raw, strategy=strategy)):
                chunks_text.append(c)
                metas_local.append({
                    "source": rel, "type": "docx", "chunk_id": i, "file": fpath.name,
                })

        elif suffix in IMAGE_EXTENSIONS:
            chunks_text, metas_local = _process_image(fpath, rel, mm_mode)

        else:
            print(f"  [忽略] 不支持的文件类型: {fpath.name}")
            continue

        all_new_chunks.extend(chunks_text)
        all_new_metas.extend(metas_local)

    refreshed = bool(refresh_sources)
    if all_new_chunks:
        print(f"\n[INFO] 正在为 {len(all_new_chunks)} 个片段生成 Embedding...")
        from utils import (
            get_configured_embedding_model,
            get_loaded_embedding_model_name,
            reset_embedding_cache,
            save_db_embedding_meta,
        )

        reset_embedding_cache()
        save_db_embedding_meta(
            get_configured_embedding_model(),
            extra={
                "embedding_backend": MODEL_BACKEND,
                "chunk_strategy": strategy,
                "multimodal_mode": mm_mode,
            },
        )
        vecs = embed_texts(all_new_chunks)
        for chunk, meta, vec in zip(all_new_chunks, all_new_metas, vecs):
            db.add(chunk, meta, vec)
        loaded = get_loaded_embedding_model_name()
        if loaded and loaded != get_configured_embedding_model():
            save_db_embedding_meta(
                loaded,
                extra={
                    "embedding_backend": MODEL_BACKEND,
                    "chunk_strategy": strategy,
                    "multimodal_mode": mm_mode,
                },
            )
        db.save(db_path)
    elif refreshed and VectorDB().exists(db_path):
        db.save(db_path)
        print("[INFO] 向量库已更新（重新索引上传文件）")
    else:
        print("[INFO] 没有新文件需要入库")

    return db
