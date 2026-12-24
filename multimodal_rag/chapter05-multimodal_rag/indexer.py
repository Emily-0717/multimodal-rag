"""薄封装，保持向后兼容。"""
from core.vector_db import VectorDB
from core.indexer import build_index, extract_text_from_docx, extract_text_from_file, extract_text_from_pdf

__all__ = [
    "VectorDB", "build_index", "extract_text_from_file",
    "extract_text_from_pdf", "extract_text_from_docx",
]
