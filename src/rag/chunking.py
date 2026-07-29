"""Text chunking module with overlap support for semantic preservation."""
import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    chunk_id: str
    texte: str
    page: int = 0
    doc_id: Optional[str] = None
    titre_papier: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert chunk to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert chunk to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


class TextChunker:
    """Splits text into overlapping chunks while preserving semantics."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50) -> None:
        """
        Initialize the chunker.

        Args:
            chunk_size: Target size of each chunk in characters
            overlap: Number of overlapping characters between chunks
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(
        self,
        text: str,
        doc_id: str,
        titre_papier: str = "",
        page: int = 0,
    ) -> list[Chunk]:
        """
        Split text into overlapping chunks.

        Args:
            text: Text to chunk
            doc_id: Document identifier (e.g., 'arxiv_2405.xxxxx')
            titre_papier: Paper title for metadata
            page: Page number (default 0)

        Returns:
            List of Chunk objects with metadata
        """
        if not text or not text.strip():
            return []

        text = text.strip()
        chunks: list[Chunk] = []
        start = 0
        chunk_index = 0
        iteration = 0
        max_iterations = len(text) + 1000  # Safety limit to prevent infinite loops

        while start < len(text) and iteration < max_iterations:
            iteration += 1

            end = min(start + self.chunk_size, len(text))

            # Avoid cutting mid-word: back up to the last space before end
            if end < len(text):
                last_space = text.rfind(" ", start, end)
                if last_space > start:
                    end = last_space

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_id = f"{doc_id}_p{page}_c{chunk_index}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        texte=chunk_text,
                        doc_id=doc_id,
                        titre_papier=titre_papier,
                        page=page,
                    )
                )
                chunk_index += 1

            # If we reached the end, stop after adding this chunk
            if end >= len(text):
                break

            # Move to next chunk with overlap
            # Safety: ensure we always progress at least 1 char to avoid infinite loop
            start = max(end - self.overlap, start + 1)
            if start >= len(text):
                break

        if iteration >= max_iterations:
            logger.warning(f"Chunking hit iteration limit ({max_iterations}) for {doc_id} page {page}")

        return chunks

    def chunk_document(
        self,
        text: str,
        doc_id: str,
        titre_papier: str = "",
        pages_metadata: Optional[dict[int, str]] = None,
    ) -> list[Chunk]:
        """
        Split a full document text into chunks, respecting page breaks.

        Args:
            text: Full document text
            doc_id: Document identifier
            titre_papier: Paper title
            pages_metadata: Optional dict mapping page numbers to page text.
                          If None, text is treated as a single page.

        Returns:
            List of Chunk objects with page metadata
        """
        chunks: list[Chunk] = []

        if pages_metadata:
            for page_num, page_text in pages_metadata.items():
                chunks.extend(self.chunk_text(page_text, doc_id, titre_papier, page=page_num))
        else:
            chunks = self.chunk_text(text, doc_id, titre_papier, page=0)

        return chunks

    def merge_chunks(self, chunks: list[Chunk], num_chunks: int) -> list[Chunk]:
        """
        Merge consecutive chunks (for document summarization).

        Args:
            chunks: List of chunks to merge
            num_chunks: Number of chunks to merge into

        Returns:
            List of merged chunks (exact target count or fewer)
        """
        if not chunks:
            return []

        if num_chunks >= len(chunks):
            return chunks

        merged: list[Chunk] = []

        # Divide chunks equitably across num_chunks groups
        for i in range(num_chunks):
            start_idx = (i * len(chunks)) // num_chunks
            end_idx = ((i + 1) * len(chunks)) // num_chunks

            group = chunks[start_idx:end_idx]
            if not group:
                continue

            merged_text = " ".join(c.texte for c in group)
            merged_chunk = Chunk(
                chunk_id=f"{group[0].chunk_id}_merged_{i}",
                texte=merged_text,
                doc_id=group[0].doc_id,
                titre_papier=group[0].titre_papier,
                page=group[0].page,
            )
            merged.append(merged_chunk)

        return merged
