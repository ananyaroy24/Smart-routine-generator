from __future__ import annotations

import json
from typing import Any

import chromadb
from sklearn.feature_extraction.text import HashingVectorizer

from app_config import AppConfig
from data_loader import CSVPack


class HashingEmbedder:
    def __init__(self, dimensions: int = 384) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=dimensions,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        matrix = self.vectorizer.transform(texts)
        return matrix.toarray().astype("float32").tolist()


class VectorIndex:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.chroma_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.config.chroma_path))
        self.embedder = HashingEmbedder()
        self.state_path = self.config.chroma_path / "index_state.json"

    def _build_documents(self, pack: CSVPack) -> list[dict[str, Any]]:
        documents: list[dict[str, Any]] = []
        for table_name, frame in pack.tables.items():
            filled = frame.fillna("")
            key_column = str(filled.columns[0])
            for row_number, (_, row) in enumerate(filled.iterrows(), start=2):
                row_dict = row.to_dict()
                row_id = str(row_dict.get("section_key") or row_dict.get(key_column) or f"{table_name}-{row_number}")
                text_parts = [f"table: {table_name}", f"row_id: {row_id}"]
                for column, value in row_dict.items():
                    text_parts.append(f"{column}: {value}")
                documents.append(
                    {
                        "id": f"{table_name}:{row_number}:{row_id}",
                        "text": " | ".join(text_parts),
                        "metadata": {
                            "table": table_name,
                            "row_id": row_id,
                            "row_number": row_number,
                        },
                    }
                )
        return documents

    def _write_state(self, pack: CSVPack, doc_count: int) -> None:
        self.state_path.write_text(
            json.dumps({"fingerprint": pack.fingerprint, "doc_count": doc_count}, indent=2),
            encoding="utf-8",
        )

    def _load_state(self) -> dict[str, Any] | None:
        if not self.state_path.exists():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def ensure_index(self, pack: CSVPack, force_rebuild: bool = False) -> dict[str, Any]:
        state = self._load_state()
        if not force_rebuild and state and state.get("fingerprint") == pack.fingerprint:
            return state
        return self.rebuild(pack)

    def rebuild(self, pack: CSVPack) -> dict[str, Any]:
        try:
            self.client.delete_collection(self.config.collection_name)
        except Exception:
            pass

        collection = self.client.get_or_create_collection(
            name=self.config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        documents = self._build_documents(pack)
        embeddings = self.embedder.embed_texts([item["text"] for item in documents])

        batch_size = 200
        for start in range(0, len(documents), batch_size):
            chunk = documents[start : start + batch_size]
            collection.upsert(
                ids=[item["id"] for item in chunk],
                documents=[item["text"] for item in chunk],
                metadatas=[item["metadata"] for item in chunk],
                embeddings=embeddings[start : start + batch_size],
            )

        state = {"fingerprint": pack.fingerprint, "doc_count": len(documents)}
        self._write_state(pack, len(documents))
        return state

    def query(self, query_text: str, limit: int | None = None) -> list[dict[str, Any]]:
        collection = self.client.get_collection(self.config.collection_name)
        query_embedding = self.embedder.embed_texts([query_text])[0]
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=limit or self.config.retrieval_limit,
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        rows: list[dict[str, Any]] = []
        for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
            rows.append(
                {
                    "table": metadata.get("table", "unknown"),
                    "row_id": metadata.get("row_id", ""),
                    "distance": round(float(distance), 4),
                    "text": document,
                }
            )
        return rows
