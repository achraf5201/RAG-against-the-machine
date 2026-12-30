"""Small helper utilities shared by the RAG pipeline."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Union


class Tools:
    """Collection of static helpers (JSON loading, tokenizing, errors)."""

    @staticmethod
    def _load_metadata(path: Union[str, Path]) -> Any:
        """Load a JSON file.

        Args:
            path: Path of the JSON file to read.

        Returns:
            The parsed JSON content.
        """
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def print_and_exit(e: Union[BaseException, str]) -> NoReturn:
        """Print an error and terminate the process.

        Args:
            e: The exception or message to print.

        Raises:
            SystemExit: Always.
        """
        print(e)
        exit()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Tokenize text for indexing and searching.

        Identifiers are kept whole and also split on underscores and
        camelCase, so ``getUserName`` matches "user name". Digits are
        kept and simple plurals are reduced to the singular.

        Args:
            text: The text to tokenize, in its original case.

        Returns:
            The lowercase tokens.
        """
        tokens = []
        for word in re.findall(r"\w+", text):
            parts = re.findall(
                r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+|[^\W\d_A-Za-z]+", word)
            found = [word] + parts if parts != [word] else [word]
            for token in found:
                token = token.lower()
                if (len(token) > 3 and token.endswith("s")
                        and not token.endswith("ss")):
                    token = token[:-1]
                tokens.append(token)
        return tokens

    @staticmethod
    def split(chunks: List[str]) -> List[List[str]]:
        """Tokenize several chunks.

        Args:
            chunks: A list of strings to tokenize.

        Returns:
            One list of tokens per chunk.
        """
        return [Tools.tokenize(chunk) for chunk in chunks]

    @staticmethod
    def load_chunk_text(chunk_metadata: Dict[str, Any]) -> str:
        """Read the text of a chunk from its source file.

        Args:
            chunk_metadata: Mapping with the keys ``file_path``,
                ``first_character_index`` and ``last_character_index``.

        Returns:
            The characters of the file between the first (inclusive) and
            last (exclusive) character indexes.
        """
        text = Path(chunk_metadata["file_path"]).read_text(encoding="utf-8")
        return text[
            chunk_metadata[
                "first_character_index"
            ]:chunk_metadata["last_character_index"]]
