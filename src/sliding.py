"""Fixed-size sliding-window text splitter that breaks on whitespace."""

from typing import Any, Dict, List


class SlidingWindow:
    """Split text into consecutive chunks of at most ``chunk_size`` chars.

    Chunks are cut back to the last whitespace when possible so that
    words are not split in the middle.

    Attributes:
        chunk_size: Maximum number of characters per chunk.
    """

    def __init__(self, max_chunk_size: int) -> None:
        """Initialize the splitter.

        Args:
            max_chunk_size: Maximum chunk size in characters.

        Raises:
            ValueError: If ``max_chunk_size`` is not in ``1..10000``.
        """
        if 0 < max_chunk_size <= 10000:
            self.chunk_size = max_chunk_size
        else:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 2000"
            )

    def split_text(
        self, chunk_size: int, text: str, file_path: str
    ) -> List[Dict[str, Any]]:
        """Split one text into chunks.

        Args:
            chunk_size: Maximum number of characters per chunk.
            text: The text to split.
            file_path: Path of the file the text comes from.

        Returns:
            A list of dicts with ``page_content`` (the chunk text) and
            ``metadata`` (``file_path`` and ``first_character_index``).
        """
        chunks: List[Dict[str, Any]] = []
        i = 0

        while i < len(text):
            end = min(len(text), i + chunk_size)

            if end < len(text) and not text[end - 1].isspace():
                temp_end = end
                while temp_end > i and not text[temp_end - 1].isspace():
                    temp_end -= 1
                if temp_end > i:
                    end = temp_end

            chunk = text[i:end]

            chunks.append({
                "page_content": chunk,
                "metadata": {
                    "file_path": file_path,
                    "first_character_index": i
                }
            })
            i = end
        return chunks

    def split_documents(
        self, documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Split several documents into chunks.

        Args:
            documents: Dicts with ``page_content`` and a ``metadata``
                dict containing ``file_path``.

        Returns:
            The chunks of all documents, in order (see
            :meth:`split_text` for the format).
        """
        chunks: List[Dict[str, Any]] = []
        for document in documents:
            chunks.extend(self.split_text(
                self.chunk_size, document["page_content"],
                document["metadata"]["file_path"])
            )

        return chunks
