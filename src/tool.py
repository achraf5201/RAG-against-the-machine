"""Small helper utilities shared by the RAG pipeline."""

import json
import re
from pathlib import Path
from typing import Any, Dict, NoReturn, Union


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
    def split(chunks: Any) -> Any:
        """Tokenize chunks of text into lowercase words.

        A token is a run of the characters ``a-z`` and ``_``.

        Args:
            chunks: A list of strings to tokenize.

        Returns:
            A flat list of tokens if ``chunks`` contains exactly one
            string, otherwise a list with one list of tokens per chunk.
        """
        splits = []
        if len(chunks) == 1:
            return re.findall(r'[a-z_]+', chunks[0])

        for chunk in chunks:
            splits.append(re.findall(r'[a-z_]+', chunk))
        return splits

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
        text = Path(chunk_metadata["file_path"]).read_text()
        return text[
            chunk_metadata[
                "first_character_index"
            ]:chunk_metadata["last_character_index"]]
