"""Python-side adapter for the Rust accelerated index (astrbot_rs).

Design goals (from 设计文档):
  * Python stays the semantic owner: tokenization, stopwords, chunk metadata.
  * Rust owns the hot data structures (SQ8 vectors / tantivy BM25 / images).
  * Graceful fallback: if the extension is missing, fall back to the original
    pure-Python implementations so AstrBot still boots on any platform.

Public API mirrors the existing EmbeddingStorage / BM25 call sites so the
switch is a thin adapter, not a rewrite of AstrBot core.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

try:
    import astrbot_rs as _rs

    AVAILABLE = True
    logger.info("astrbot_rs extension loaded (v%s)", _rs.__version__)
except ImportError:  # pragma: no cover - exercised on non-amd64 platforms
    _rs = None
    AVAILABLE = False
    logger.warning("astrbot_rs unavailable; falling back to pure-Python index")


class VectorIndexAdapter:
    """Drop-in replacement for the FAISS-backed embedding storage.

    `search()` returns (distance, id) tuples, same as FAISS `index.search`.
    """

    def __init__(self, dimension: int, path: str | Path | None = None):
        self._dimension = dimension
        self._path = str(path) if path else None
        self._index = None
        if AVAILABLE:
            try:
                self._index = (
                    _rs.VectorIndex(dimension, self._path)
                    if self._path and Path(self._path).exists()
                    else _rs.VectorIndex(dimension)
                )
            except Exception as exc:  # noqa: BLE001 - never break boot
                logger.warning("failed to init Rust VectorIndex: %s", exc)
        # Python fallback buffers
        self._py_vectors: list[list[float]] = []
        self._py_ids: list[int] = []
        self._py_dim = dimension

    def add(self, vectors: Sequence[Sequence[float]], ids: Sequence[int]) -> None:
        flat = [float(v) for vec in vectors for v in vec]
        id_list = [int(i) for i in ids]
        if self._index is not None:
            self._index.add(flat, id_list)
            return
        self._py_vectors.extend([list(vec) for vec in vectors])
        self._py_ids.extend(id_list)

    def search(self, vector: Sequence[float], k: int) -> list[tuple[float, int]]:
        if self._index is not None:
            return self._index.search([float(v) for v in vector], k)
        # fallback: brute force numpy-free L2
        scored = []
        for vec, idx in zip(self._py_vectors, self._py_ids):
            dist = sum((a - b) ** 2 for a, b in zip(vec, vector))
            scored.append((dist, idx))
        scored.sort(key=lambda x: x[0])
        return scored[:k]

    def delete(self, ids: Iterable[int]) -> None:
        id_list = [int(i) for i in ids]
        if self._index is not None:
            self._index.delete(id_list)
            return
        remove = set(id_list)
        kept = [
            (v, i) for v, i in zip(self._py_vectors, self._py_ids) if i not in remove
        ]
        self._py_vectors = [v for v, _ in kept]
        self._py_ids = [i for _, i in kept]

    def save(self, path: str | Path | None = None) -> None:
        if self._index is not None:
            self._index.save(str(path) if path else self._path)
            return
        # fallback pickle
        import pickle

        target = Path(path or self._path or "vector_index.pkl")
        target.write_bytes(
            pickle.dumps((self._py_dim, self._py_vectors, self._py_ids))
        )

    def __len__(self) -> int:
        return len(self._index) if self._index is not None else len(self._py_ids)

    def memory_bytes(self) -> int:
        return self._index.memory_bytes() if self._index is not None else -1


class Bm25IndexAdapter:
    """Drop-in replacement for the in-RAM rank_bm25 fallback.

    Python callers pass already-tokenized text (space-separated terms); the
    Rust side stores postings on disk via tantivy instead of in RAM.
    """

    def __init__(self, path: str | Path):
        self._path = str(path)
        self._index = None
        if AVAILABLE:
            try:
                self._index = _rs.Bm25Index(self._path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("failed to init Rust Bm25Index: %s", exc)
        self._py_docs: dict[str, str] = {}

    def add_documents(self, docs: Iterable[tuple[str, str]]) -> None:
        doc_list = list(docs)
        if self._index is not None:
            self._index.add_documents(doc_list)
            return
        for chunk_id, text in doc_list:
            self._py_docs[chunk_id] = text

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        if self._index is not None:
            return self._index.search(query, limit)
        # fallback: simple term frequency, no BM25 scoring
        terms = query.split()
        scored = [
            (cid, float(sum(text.count(t) for t in terms)))
            for cid, text in self._py_docs.items()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def doc_count(self) -> int:
        return self._index.doc_count() if self._index is not None else len(self._py_docs)


def thumbnail(data: bytes, max_w: int, max_h: int, fmt: str = "png") -> bytes:
    if AVAILABLE:
        return _rs.image_thumbnail(data, max_w, max_h, fmt)
    from io import BytesIO

    from PIL import Image

    img = Image.open(BytesIO(data))
    img.thumbnail((max_w, max_h))
    buf = BytesIO()
    img.save(buf, format=fmt.upper())
    return buf.getvalue()
