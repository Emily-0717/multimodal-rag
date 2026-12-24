"""后端分发测试：不请求 API，也不下载真实模型。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class _Retriever:
    def search(self, *_args, **_kwargs):
        return [{"metadata": {"file": "sample.txt"}, "chunk": "上下文内容", "score": 0.9}]


class _Chat:
    def generate(self, *_args, **_kwargs):
        return "API answer"


class _Embedder:
    def encode(self, texts, **_kwargs):
        return np.ones((len(texts), 3), dtype=np.float32)


class _Reranker:
    def predict(self, pairs):
        return np.arange(len(pairs), dtype=np.float32)


class BackendRoutingTests(unittest.TestCase):
    def test_local_api_chat_does_not_load_openmind(self):
        import core.qa_engine as qa_engine

        with (
            patch.object(qa_engine, "MODEL_BACKEND", "local_api"),
            patch("core.local_backend.load_local_chat_model", return_value=_Chat()) as load_chat,
        ):
            result = qa_engine.answer("问题", _Retriever(), show_sources=False)

        self.assertEqual(result["answer"], "API answer")
        load_chat.assert_called_once()

    def test_local_api_embedding_uses_huggingface_adapter(self):
        import utils

        original_meta_path = utils._META_PATH
        with tempfile.TemporaryDirectory() as temp_dir:
            utils._META_PATH = Path(temp_dir) / "meta.json"
            utils.save_db_embedding_meta(
                "test-embedder", extra={"embedding_backend": "local_api"}
            )
            utils.reset_embedding_cache()
            with (
                patch.object(utils, "MODEL_BACKEND", "local_api"),
                patch.object(utils, "HF_EMBEDDING_MODEL", "test-embedder"),
                patch("core.local_backend.load_hf_embedder", return_value=_Embedder()) as load_embedder,
            ):
                vectors = utils.embed_texts(["a", "b"])

            self.assertEqual(vectors.shape, (2, 3))
            load_embedder.assert_called_once_with("test-embedder")
            utils.reset_embedding_cache()
        utils._META_PATH = original_meta_path

    def test_local_api_reranker_uses_huggingface_adapter(self):
        import strategies.retrieval.rerank as rerank

        rerank._reranker = None
        rerank._reranker_attempted = False
        with (
            patch.object(rerank, "MODEL_BACKEND", "local_api"),
            patch("core.local_backend.load_hf_reranker", return_value=_Reranker()) as load_reranker,
        ):
            model = rerank.get_reranker()

        self.assertIsInstance(model, _Reranker)
        load_reranker.assert_called_once_with(rerank.HF_RERANK_MODEL)


if __name__ == "__main__":
    unittest.main()
