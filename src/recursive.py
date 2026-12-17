"""Recursive text splitter that prefers code and paragraph boundaries."""

from typing import Any, Dict, List


class RecursiveCharacterTextSplitter:
    """Split text recursively using a prioritized list of separators.

    Attributes:
        chunk_size: Maximum number of characters per chunk.
        separators: Separators tried in order, from coarsest to finest.
    """

    def __init__(self, max_chunk_size: int) -> None:
        """Initialize the splitter.

        Args:
            max_chunk_size: Maximum chunk size in characters.

        Raises:
            ValueError: If ``max_chunk_size`` is not in ``1..2000``.
        """
        if 0 < max_chunk_size <= 2000:
            self.chunk_size = max_chunk_size
        else:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 2000"
            )
        self.separators = [
            "\nclass",
            "\ndef",
            "\n\n",
            "\n",
            " ",
            ""
        ]

    def merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """Merge small pieces into chunks not exceeding ``chunk_size``.

        Args:
            splits: Small pieces of text, in order.
            separator: String inserted between merged pieces.

        Returns:
            The merged chunks. Empty pieces are skipped.
        """
        chunks = []
        current = ""

        for split in splits:
            if split == "":
                continue

            candidate = current + (separator if current else "") + split

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = split

        if current:
            chunks.append(current)
        return chunks

    def split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split a text into chunks.

        Args:
            text: The text to split.
            separators: Separators to try, in priority order. The first
                one present in ``text`` is used; pieces that are still too
                long are split with the remaining separators.

        Returns:
            The list of chunks, each at most ``chunk_size`` characters.
        """
        good_splits = []
        final_chunks = []
        new_separators = []
        separator = ""

        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        for split in splits:
            if len(split) <= self.chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged = self.merge_splits(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []
                if new_separators:
                    outer_chunks = self.split_text(split, new_separators)
                    final_chunks.extend(outer_chunks)
                else:
                    for i in range(0, len(split), self.chunk_size):
                        final_chunks.append(split[i: i + self.chunk_size])

        if good_splits:
            merged = self.merge_splits(good_splits, separator)
            final_chunks.extend(merged)

        return final_chunks

    def split_documents(
        self, documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Split several documents into chunks with position metadata.

        Args:
            documents: Dicts with ``page_content`` and a ``metadata``
                dict containing ``file_path``.

        Returns:
            Dicts with ``page_content`` and ``metadata``. The metadata
            holds ``file_path`` and, when the chunk is found in the
            source text, ``first_character_index``.
        """
        chunks: List[Dict[str, Any]] = []
        for document in documents:
            index = 0
            text = document["page_content"]
            file_path = document["metadata"]["file_path"]

            chunks_document = self.split_text(text, self.separators)
            for chunk in chunks_document:

                found = text.find(chunk, index)
                metadata: Dict[str, Any] = {"file_path": file_path}

                if found != -1:
                    metadata["first_character_index"] = found
                    index = found + len(chunk)
                else:
                    metadata["first_character_index"] = index
                    index += len(chunk)

                chunks.append({
                    "page_content": chunk,
                    "metadata": metadata
                })
        return chunks


def _chunk_code(self, file: Path) -> list[ChunkData]:
        """Chunk Python source code along class and function boundaries."""
        try:
            text = file.read_text()
        except OSError as e:
            print(f"Could not read {file}: {e}")
            return []

        separators = [
            "\nclass ",
            "\ndef ",
            "\n    def ",
            "\n\n",
            "\n",
            " ",
        ]
        overlap = int(self.max_chunk_size * 0.15)
        min_split = int(self.max_chunk_size * 0.3)
        chunks: list[ChunkData] = []
        start = 0

        while start < len(text):
            end = min(start + self.max_chunk_size, len(text))
            if end < len(text):
                window = text[start:end]
                for sep in separators:
                    pos = window.rfind(sep)
                    if pos >= min_split:
                        end = start + pos
                        break

            chunks.append(
                ChunkData(
                    file_path=str(file),
                    content=text[start:end],
                    first_character_index=start,
                    last_character_index=end,
                )
            )
            if end == len(text):
                break
            start = end - overlap

        return chunks