"""Python splitter that cuts at class and function boundaries."""

import re
from typing import Any, Dict, List

from src.sliding import cut_points

DEFINITION = re.compile(
    r"^([ \t]*)(?:async[ \t]+def|def|class)[ \t]+(\w+)", re.MULTILINE)
# A definition together with the decorators right above it.
BOUNDARY = re.compile(
    r"^(?:[ \t]*@.*\n)*[ \t]*(?:async[ \t]+def|def|class)[ \t]",
    re.MULTILINE)


class RecursiveCharacterTextSplitter:
    """Split Python source, keeping definitions whole when they fit.

    Attributes:
        chunk_size: Maximum number of characters per chunk.
    """

    def __init__(self, max_chunk_size: int) -> None:
        """Initialize the splitter.

        Args:
            max_chunk_size: Maximum chunk size in characters.

        Raises:
            ValueError: If ``max_chunk_size`` is not in ``1..2000``.
        """
        if not 0 < max_chunk_size <= 2000:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 2000"
            )
        self.chunk_size = max_chunk_size

    def split_documents(
        self, documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Split several documents into chunks with position metadata.

        Args:
            documents: Dicts with ``page_content`` and a ``metadata``
                dict containing ``file_path``.

        Returns:
            Dicts with ``page_content``, ``index_text`` (path, enclosing
            class/function names and content, used only for search) and
            ``metadata``.
        """
        chunks: List[Dict[str, Any]] = []
        for document in documents:
            text = document["page_content"]
            file_path = document["metadata"]["file_path"]
            definitions = list(DEFINITION.finditer(text))
            boundaries = [m.start() for m in BOUNDARY.finditer(text)]

            for start, end in cut_points(text, self.chunk_size, boundaries):
                content = text[start:end]
                # Find the definitions that enclose the first code line.
                first = re.search(r"^([ \t]*)\S", content, re.MULTILINE)
                indent = len(first.group(1)) if first else 0
                names: List[str] = []
                for match in reversed(definitions):
                    if match.start() >= start:
                        continue
                    if len(match.group(1)) < indent:
                        names.insert(0, match.group(2))
                        indent = len(match.group(1))
                context = " ".join([file_path] + names)
                chunks.append({
                    "page_content": content,
                    "index_text": context + "\n" + content,
                    "metadata": {
                        "file_path": file_path,
                        "first_character_index": start
                    }
                })
        return chunks
