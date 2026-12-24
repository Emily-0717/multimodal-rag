"""向量数据库：ChromaDB 持久化 + 内存缓存（供 BM25 / 混合检索）。"""
import os
import shutil

import chromadb
import numpy as np

COLLECTION_NAME = "rag_chunks"


class VectorDB:
    def __init__(self):
        self.chunks: list[str] = []
        self.metadata: list[dict] = []
        self.vectors: np.ndarray | None = None
        self._client: chromadb.ClientAPI | None = None
        self._collection = None
        self._chroma_path: str | None = None
        self._synced_count = 0

    @staticmethod
    def _chroma_path_for(db_path: str) -> str:
        return os.path.join(db_path, "chroma")

    def _chunk_id(self, idx: int) -> str:
        return f"chunk_{idx:06d}"

    @staticmethod
    def _sanitize_meta(meta: dict) -> dict:
        out: dict = {}
        for key, value in meta.items():
            if isinstance(value, (str, int, float, bool)):
                out[key] = value
            elif value is not None:
                out[key] = str(value)
        return out

    def _get_collection(self, db_path: str):
        if self._collection is None:
            chroma_path = self._chroma_path_for(db_path)
            os.makedirs(chroma_path, exist_ok=True)
            self._chroma_path = chroma_path
            self._client = chromadb.PersistentClient(path=chroma_path)
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def _chroma_has_data(self, db_path: str) -> bool:
        chroma_path = self._chroma_path_for(db_path)
        if not os.path.isdir(chroma_path):
            return False
        try:
            client = chromadb.PersistentClient(path=chroma_path)
            coll = client.get_collection(COLLECTION_NAME)
            return coll.count() > 0
        except Exception:
            return False

    def _load_from_chroma(self, db_path: str):
        coll = self._get_collection(db_path)
        data = coll.get(include=["embeddings", "documents", "metadatas"])
        ids = data["ids"]
        if not ids:
            return

        order = sorted(range(len(ids)), key=lambda i: ids[i])
        self.chunks = [data["documents"][i] for i in order]
        self.metadata = [data["metadatas"][i] for i in order]
        embeddings = [data["embeddings"][i] for i in order]
        self.vectors = np.asarray(embeddings, dtype=float)
        self._synced_count = len(self.chunks)

    def add(self, chunk: str, meta: dict, vector: np.ndarray):
        self.chunks.append(chunk)
        self.metadata.append(meta)
        if self.vectors is None:
            self.vectors = vector.reshape(1, -1)
        else:
            self.vectors = np.vstack([self.vectors, vector.reshape(1, -1)])

    def remove_sources(self, sources: set[str]) -> int:
        """按 source 路径删除片段，返回删除数量。"""
        if not sources or not self.chunks:
            return 0

        norm_sources = set()
        for source in sources:
            norm_sources.add(source)
            norm_sources.add(source.replace("/", "\\"))
            norm_sources.add(source.replace("\\", "/"))

        keep_idx = [
            i for i, meta in enumerate(self.metadata)
            if meta.get("source") not in norm_sources
        ]
        removed = len(self.chunks) - len(keep_idx)
        if removed == 0:
            return 0

        self.chunks = [self.chunks[i] for i in keep_idx]
        self.metadata = [self.metadata[i] for i in keep_idx]
        if self.vectors is not None and keep_idx:
            self.vectors = self.vectors[keep_idx]
        else:
            self.vectors = None
        self._synced_count = 0
        return removed

    def save(self, db_path: str):
        os.makedirs(db_path, exist_ok=True)
        if not self.chunks:
            if self._chroma_has_data(db_path):
                if self._client is not None:
                    self._client.delete_collection(COLLECTION_NAME)
                    self._collection = self._client.get_or_create_collection(
                        name=COLLECTION_NAME,
                        metadata={"hnsw:space": "cosine"},
                    )
            self._synced_count = 0
            print(f"[INFO] ChromaDB 向量库已保存至 {db_path}，共 0 个片段")
            return

        coll = self._get_collection(db_path)
        if self._synced_count == 0 and coll.count() > 0 and self._client is not None:
            self._client.delete_collection(COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            coll = self._collection

        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for idx in range(self._synced_count, len(self.chunks)):
            ids.append(self._chunk_id(idx))
            embeddings.append(self.vectors[idx].tolist())
            documents.append(self.chunks[idx])
            metadatas.append(self._sanitize_meta(self.metadata[idx]))

        if ids:
            coll.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

        self._synced_count = len(self.chunks)
        print(f"[INFO] ChromaDB 向量库已保存至 {db_path}，共 {len(self.chunks)} 个片段")

    @classmethod
    def load(cls, db_path: str) -> "VectorDB":
        db = cls()
        if db._chroma_has_data(db_path):
            db._load_from_chroma(db_path)
            print(f"[INFO] ChromaDB 向量库已加载，共 {len(db.chunks)} 个片段")
            return db

        print("[INFO] 向量库为空，等待建库")
        return db

    def exists(self, db_path: str) -> bool:
        return self._chroma_has_data(db_path)

    @staticmethod
    def clear_storage(db_path: str):
        """删除 ChromaDB 持久化数据（meta.json / bm25_cache 由调用方处理）。"""
        chroma_path = VectorDB._chroma_path_for(db_path)
        if os.path.isdir(chroma_path):
            shutil.rmtree(chroma_path)
