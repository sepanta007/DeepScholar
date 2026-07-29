"""Embedding generation using sentence-transformers (local, no API cost)."""
import logging
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages text embeddings using sentence-transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        """
        Initialize the embedding manager.

        Args:
            model_name: Name of the sentence-transformers model to use
        """
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model {model_name}: {e}")
            raise

    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single text string.

        Args:
            text: Text to embed

        Returns:
            Embedding vector (1D numpy array)
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")

        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Embed multiple texts in batch.

        Args:
            texts: List of texts to embed

        Returns:
            Embedding matrix (shape: [num_texts, embedding_dim])
        """
        if not texts:
            raise ValueError("Cannot embed empty list")

        # Filter out empty strings
        texts = [t for t in texts if t and t.strip()]
        if not texts:
            raise ValueError("All texts are empty after filtering")

        embeddings = self.model.encode(texts, convert_to_numpy=True, batch_size=32)
        return embeddings

    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Similarity score in range [-1, 1]
        """
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))

    def get_embedding_dimension(self) -> int:
        """
        Get the dimensionality of embeddings produced by this model.

        Returns:
            Dimension of embedding vectors
        """
        # Lazy initialization: embed a dummy text to get dimension
        dummy_embedding = self.embed_text("test")
        return len(dummy_embedding)

    @staticmethod
    def cosine_similarity_batch(
        query_embedding: np.ndarray, embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Compute cosine similarity between one query and multiple embeddings.

        Args:
            query_embedding: Single embedding vector
            embeddings: Matrix of embeddings (shape: [num_embeddings, dim])

        Returns:
            Array of similarities (shape: [num_embeddings])
        """
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be 2D array")
        if query_embedding.shape[0] != embeddings.shape[1]:
            raise ValueError(
                "query_embedding dimension must match embeddings dimension"
            )

        # Normalize
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        embeddings_norm = embeddings / (
            np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
        )

        # Cosine similarity
        similarities = np.dot(embeddings_norm, query_norm)
        return similarities
