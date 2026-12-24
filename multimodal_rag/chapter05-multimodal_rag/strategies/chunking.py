"""分块策略：fixed（固定窗口）与 paragraph（按段落）。"""
from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_fixed(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def chunk_paragraph(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """按空行分段，超长段落再按固定窗口切分。"""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return chunk_fixed(text, chunk_size, overlap)

    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            chunks.extend(chunk_fixed(para, chunk_size, overlap))
    return chunks


def chunk_text(text: str, strategy: str = "fixed",
               chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if strategy == "paragraph":
        return chunk_paragraph(text, chunk_size, overlap)
    return chunk_fixed(text, chunk_size, overlap)
