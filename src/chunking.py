"""Split source documents into overlapping, character-indexed chunks."""

from src.recursive import RecursiveCharacterTextSplitter
from src.sliding import SlidingWindow
from pathlib import Path
from typing import List, Any, Union
# from src.models import MinimalSource


class Chunking:
    """Load files from a directory and split them into chunks.

    Python files use a recursive splitter, Markdown and text files use a
    sliding window.

    Attributes:
        chunks: Chunks produced so far (``page_content`` and
            ``metadata`` with file path and character indexes).
        max_chunk_size: Maximum chunk size in characters.
        path: Root directory searched recursively for files.
    """

    def __init__(self, path: Path, max_chunk_size: int) -> None:
        """Initialize the chunker.

        Args:
            path: Root directory containing the files to chunk.
            max_chunk_size: Maximum chunk size in characters.
        """
        self.chunks: List[Any] = []
        self.max_chunk_size = max_chunk_size
        self.path = path

    def load_documents(self, extension: str) -> List[Any]:
        """Read all files matching a glob pattern under ``path``.

        Args:
            extension: Glob pattern such as ``"*.py"``.

        Returns:
            A list of dicts with ``page_content`` (the file content) and
            ``metadata`` (``file_path``).
        """

        documents = []

        for filename in self.path.rglob(extension):
            with open(filename, encoding="utf-8") as f:
                content = f.read()

            documents.append(
                {
                    "page_content": content,
                    "metadata": {"file_path": str(filename)},
                }
            )
        return documents

    def chunking(self, extention: str) -> None:
        """Chunk every file matching a pattern and store the chunks.

        Adds ``last_character_index`` to each chunk's metadata and
        appends the chunks to :attr:`chunks`.

        Args:
            extention: ``"*.py"`` (recursive splitter) or ``"*.md"`` /
                ``"*.txt"`` (sliding window).
        """

        text_splitter: Union[RecursiveCharacterTextSplitter, SlidingWindow]
        if extention == "*.py":
            text_splitter = RecursiveCharacterTextSplitter(
                self.max_chunk_size)
        elif extention in ["*.md", "*.txt"]:
            text_splitter = SlidingWindow(self.max_chunk_size)

        for chunk in text_splitter.split_documents(
                self.load_documents(extention)):
            metadata = chunk["metadata"]
            metadata[
                "last_character_index"
            ] = metadata["first_character_index"] + len(chunk["page_content"])
            self.chunks.append(chunk)

    def chunking_python(self) -> None:
        """Chunk all ``*.py`` files."""
        self.chunking("*.py")

    def chunking_markdown(self) -> None:
        """Chunk all ``*.md`` files."""
        self.chunking("*.md")

    def chunking_text(self) -> None:
        """Chunk all ``*.txt`` files."""
        self.chunking("*.txt")
