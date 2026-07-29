"""Vector store wrapper for ChromaDB with document management."""
import json
import logging
from typing import Optional

import chromadb

from src.config import CHROMA_DB_PATH, COLLECTION_NAME
from src.rag.chunking import Chunk
from src.rag.embeddings import EmbeddingManager

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages vector storage and retrieval using ChromaDB."""

    def __init__(
        self,
        db_path: str = str(CHROMA_DB_PATH),
        collection_name: str = COLLECTION_NAME,
        embedding_manager: Optional[EmbeddingManager] = None,
    ) -> None:
        """
        Initialize the vector store.

        Args:
            db_path: Path to ChromaDB persistence directory
            collection_name: Name of the collection to use
            embedding_manager: EmbeddingManager instance (created if None)
        """
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_manager = embedding_manager or EmbeddingManager()

        # Initialize ChromaDB client with persistent storage
        self.client = chromadb.PersistentClient(path=db_path)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(f"Initialized vector store at {db_path} (collection: {collection_name})")

    def ingest_chunks(
        self,
        chunks: list[Chunk],
    ) -> dict[str, bool | int | str | None]:
        """
        Ingest a list of chunks into the vector store.

        Args:
            chunks: List of Chunk objects to ingest

        Returns:
            Status dict with {success, count, error}
        """
        if not chunks:
            return {"success": False, "count": 0, "error": "No chunks to ingest"}

        try:
            ids = [c.chunk_id for c in chunks]
            texts = [c.texte for c in chunks]
            metadatas = [
                {
                    "doc_id": c.doc_id or "",
                    "titre_papier": c.titre_papier or "",
                    "page": c.page,
                }
                for c in chunks
            ]

            # Embed texts
            embeddings = self.embedding_manager.embed_texts(texts)

            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=metadatas,
            )

            logger.info(f"Ingested {len(chunks)} chunks into collection {self.collection_name}")
            return {"success": True, "count": len(chunks), "error": None}

        except Exception as e:
            error_msg = f"Failed to ingest chunks: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "count": 0, "error": error_msg}

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        doc_id_filter: Optional[str] = None,
    ) -> dict[str, bool | list | str | None]:
        """
        Query the vector store for similar chunks.

        Args:
            query_text: Query text to search for
            top_k: Number of top results to return
            doc_id_filter: Optional document ID to filter results

        Returns:
            Status dict with {success, results, error}
            Each result: {chunk_id, texte, doc_id, titre_papier, page, similarity}
        """
        if not query_text or not query_text.strip():
            return {"success": False, "results": [], "error": "Empty query"}

        try:
            where_filter = None
            if doc_id_filter:
                where_filter = {"doc_id": {"$eq": doc_id_filter}}

            # Embed the query with the SAME local model used for ingestion.
            # (Passing query_texts= would make ChromaDB pull its own ONNX model,
            # causing a ~79MB surprise download and an embedding-model mismatch.)
            query_embedding = self.embedding_manager.embed_text(query_text)

            response = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            results = []
            if response["ids"] and response["ids"][0]:
                for i, chunk_id in enumerate(response["ids"][0]):
                    metadata = response["metadatas"][0][i]
                    # ChromaDB returns distances, convert to similarity (1 - distance for cosine)
                    similarity = 1 - response["distances"][0][i]
                    results.append(
                        {
                            "chunk_id": chunk_id,
                            "texte": response["documents"][0][i],
                            "doc_id": metadata.get("doc_id"),
                            "titre_papier": metadata.get("titre_papier"),
                            "page": metadata.get("page", 0),
                            "similarity": float(similarity),
                        }
                    )

            return {"success": True, "results": results, "error": None}

        except Exception as e:
            error_msg = f"Query failed: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "results": [], "error": error_msg}

    def get_document_chunks(self, doc_id: str) -> list[Chunk]:
        """
        Retrieve all chunks from a specific document.

        Args:
            doc_id: Document ID to retrieve

        Returns:
            List of Chunk objects from the document
        """
        try:
            response = self.collection.get(
                where={"doc_id": {"$eq": doc_id}},
                include=["documents", "metadatas"],
            )

            chunks = []
            for i, chunk_id in enumerate(response["ids"]):
                metadata = response["metadatas"][i]
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        texte=response["documents"][i],
                        doc_id=metadata.get("doc_id"),
                        titre_papier=metadata.get("titre_papier"),
                        page=metadata.get("page", 0),
                    )
                )

            return chunks

        except Exception as e:
            logger.error(f"Failed to retrieve chunks for {doc_id}: {str(e)}")
            return []

    def delete_document(self, doc_id: str) -> dict[str, bool | str | None]:
        """
        Delete all chunks from a document.

        Args:
            doc_id: Document ID to delete

        Returns:
            Status dict with {success, error}
        """
        try:
            self.collection.delete(where={"doc_id": {"$eq": doc_id}})
            logger.info(f"Deleted document {doc_id} from vector store")
            return {"success": True, "error": None}

        except Exception as e:
            error_msg = f"Failed to delete document {doc_id}: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "error": error_msg}

    def clear_collection(self) -> dict[str, bool | str | None]:
        """
        Clear all chunks from the collection.

        Returns:
            Status dict with {success, error}
        """
        try:
            # Delete and recreate collection
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"Cleared collection {self.collection_name}")
            return {"success": True, "error": None}

        except Exception as e:
            error_msg = f"Failed to clear collection: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "error": error_msg}

    def get_collection_stats(self) -> dict:
        """
        Get statistics about the current collection.

        Returns:
            Dict with collection metadata
        """
        try:
            count = self.collection.count()
            return {
                "success": True,
                "collection_name": self.collection_name,
                "total_chunks": count,
                "embedding_dimension": self.embedding_manager.get_embedding_dimension(),
            }
        except Exception as e:
            logger.error(f"Failed to get collection stats: {str(e)}")
            return {"success": False, "error": str(e)}
