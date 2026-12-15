import json
import re
from pathlib import Path


class Tools:
    @staticmethod
    def _load_metadata(path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def print_and_exit(e: BaseException) -> None:
        """Print an error and terminate the process.

        Args:
            e: The exception to print.

        Raises:
            SystemExit: Always.
        """
        print(e)
        exit()

    @staticmethod
    def split(chunks):
        splits = []
        if len(chunks) == 1:
            return re.findall(r'[a-z_]+', chunks[0])

        for chunk in chunks:
            splits.append(re.findall(r'[a-z_]+', chunk))
        return splits

    @staticmethod
    def load_chunk_text(self, chunk_metadata):
        pass
