"""Boundary-aware text splitting, used for Markdown and text files."""

import re
from bisect import bisect_right
from typing import Any, Dict, List

HEADING = re.compile(r"^(#{1,6})[ \t]+(.+)$", re.MULTILINE)
PARAGRAPH = re.compile(r"\n[ \t]*\n")


def cut_points(
    text: str, size: int, preferred: List[int]
) -> List[tuple]:
    """Return ``(start, end)`` ranges covering ``text`` without gaps.

    Each range is at most ``size`` characters. It ends, in order of
    preference, at a ``preferred`` offset, a blank line, a newline, a
    space, or exactly at ``size``.
    """
    paragraphs = [m.end() for m in PARAGRAPH.finditer(text)]
    ranges = []
    start = 0
    while start < len(text):
        end = start + size
        if end >= len(text):
            end = len(text)
        else:
            lowest = start + size // 3
            for points in (preferred, paragraphs):
                i = bisect_right(points, end)
                if i and points[i - 1] > lowest:
                    end = points[i - 1]
                    break
            else:
                for sep in ("\n", " "):
                    found = text.rfind(sep, lowest, end)
                    if found != -1:
                        end = found + 1
                        break
        ranges.append((start, end))
        start = end
    return ranges


class SlidingWindow:
    """Split Markdown or plain text, preferring headings and paragraphs.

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
        if not 0 < max_chunk_size <= 10000:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 10000"
            )
        self.chunk_size = max_chunk_size

    def split_text(
        self, text: str, file_path: str
    ) -> List[Dict[str, Any]]:
        """Split one text into chunks.

        Args:
            text: The text to split.
            file_path: Path of the file the text comes from.

        Returns:
            Dicts with ``page_content``, ``index_text`` (path, parent
            headings and content, used only for search) and ``metadata``.
        """
        headings = []
        if file_path.endswith(".md"):
            # Ignore "#" comments inside fenced code blocks.
            fences = [m.start() for m in re.finditer(
                r"^```", text, re.MULTILINE)]
            headings = [
                m for m in HEADING.finditer(text)
                if bisect_right(fences, m.start()) % 2 == 0
            ]
        chunks: List[Dict[str, Any]] = []
        stack: List[tuple] = []
        seen = 0
        starts = [m.start() for m in headings]
        for start, end in cut_points(text, self.chunk_size, starts):
            while seen < len(headings) and headings[seen].start() <= start:
                level = len(headings[seen].group(1))
                stack = [h for h in stack if h[0] < level]
                stack.append((level, headings[seen].group(2)))
                seen += 1
            content = text[start:end]
            context = " ".join([file_path] + [title for _, title in stack])
            chunks.append({
                "page_content": content,
                "index_text": context + "\n" + content,
                "metadata": {
                    "file_path": file_path,
                    "first_character_index": start
                }
            })
        return chunks

    def split_documents(
        self, documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Split several documents into chunks.

        Args:
            documents: Dicts with ``page_content`` and a ``metadata``
                dict containing ``file_path``.

        Returns:
            The chunks of all documents, in order.
        """
        chunks: List[Dict[str, Any]] = []
        for document in documents:
            chunks.extend(self.split_text(
                document["page_content"],
                document["metadata"]["file_path"]))
        return chunks