"""Retrieval-augmented generation pipeline: index, search, answer."""

import sys
import json
import re
from typing import Any, Dict, List, Union
from pathlib import Path
from src.chunking import Chunking
from collections import defaultdict
from src.bm25 import Bm25
from src.tool import Tools
from src.models import StudentSearchResults
from tqdm import tqdm
# from src.own_recall import Recall

class Rag:
    """BM25-based retrieval-augmented generation over local documents.

    Raw files are read from ``data/raw``, the index is stored in
    ``data/processed`` and results are written to ``data/output``. These
    directories are created if missing.

    Attributes:
        retriever: The BM25 retriever.
        dir_path: Directory holding the saved index and chunk metadata.
        raw_dir: Directory holding the files to index.
        output: Directory where search and answer results are written.
        flag: When truthy, :meth:`search` writes its result to
            ``search.json``. :meth:`search_dataset` sets it to ``0``.
    """

    def __init__(self) -> None:
        """Create the retriever and make sure the data directories exist."""
        self.dir_path = Path("data/processed")
        self.dir_path.mkdir(parents=True, exist_ok=True)
        self.raw_dir = Path("data/raw")
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.output = Path("data/output")
        self.output.mkdir(parents=True, exist_ok=True)
        self.flag = 1

    @staticmethod
    def print_and_exit(e: BaseException) -> None:
        """Print an error and terminate the process.

        Args:
            e: The exception to print.

        Raises:
            SystemExit: Always.
        """
        print(e)
        sys.exit()

    def index(self, max_chunk_size: int = 2000) -> None:
        try:
            max_chunk_size = int(max_chunk_size)
            if max_chunk_size > 2000 or max_chunk_size < 100:
                raise ValueError(
                    "max_chunk_size must be greater than 100 "
                    "and less than 2000"
                )
        except BaseException as e:
            self.print_and_exit(e)
        # try:
        self.chunking = Chunking(Path(self.raw_dir), max_chunk_size)
        self.chunking.chunking_python()
        self.chunking.chunking_markdown()
        self.chunking.chunking_text()
        self.chunks = [chunk["page_content"].lower() for chunk in self.chunking.chunks]
        chunk_metadata = [chunk["metadata"] for chunk in self.chunking.chunks]
        if len(self.chunks) == 0:
            raise ValueError("No text chunks were found.")
        # except BaseException as e:
        #     self.print_and_exit(e)

        # indexing ----------------------------------------------
        self.retriever = Bm25()
        self.corpus_tokens = Bm25.split(self.chunks)
        self.retriever.index(self.corpus_tokens)
        self.retriever.save(self.dir_path)
        # indexing ----------------------------------------------

        try:
            with open(
                self.dir_path / "metadata.json", "w", encoding="utf-8"
            ) as f:
                json.dump(chunk_metadata, f, indent=4)
        except BaseException as e:
            self.print_and_exit(e)

    def search(self, query: str, k: int) -> List[Dict[str, Any]]:
        retrieved_chunks = []
        self.retriever = Bm25()
        chunks = Tools._load_metadata(self.dir_path / "metadata.json")
        self.retriever.load_index(self.dir_path)
        query_token = Bm25.split([query.lower()])
        results = self.retriever.retrieve(query_token, min(k, len(chunks)))

        for index, score in results:
            chunk = chunks[index]
            retrieved_chunks.append(chunk)
        return retrieved_chunks

    def search_dataset(
            self, dataset_path: str, k: int, save_directory: str) -> Dict:
        """Run :meth:`search` for every question of a dataset.

        The results are saved to
        ``<save_directory>/<dataset file name>_search_results.json``.

        Args:
            dataset_path: Path to a JSON file with a ``rag_questions`` list.
            k: Number of chunks to retrieve per question.
            save_directory: Directory where the results file is written. It is
                created if missing.

        Returns:
            The ``StudentSearchResults`` data as a dictionary.

        Raises:
            SystemExit: If the dataset cannot be read.
        """
        try:
            if k <= 0:
                raise ValueError(
                    "[ERROR] Invalid value for 'top_k': Must be 1 or greater.")
        except BaseException as e:
            self.print_and_exit(e)
        self.flag = 0
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)

        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except BaseException as e:
            self.print_and_exit(e)

        search_results: List[Any] = []
        try:
            for d in tqdm(data["rag_questions"]):
                search_results.append(
                    {
                        "question_id": d["question_id"],
                        "question": d["question"],
                        "retrieved_sources": self.search(d["question"], k),
                    }
                )

        except BaseException as e:
            self.print_and_exit(e)
        try:
            result: Dict[Any, Any]
            student_search = StudentSearchResults(
                search_results=search_results, k=k)
            result = student_search.model_dump()
            dataset_filename = Path(dataset_path).stem
            save_path = path / f"{dataset_filename}_search_results.json"

            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=4)
        except BaseException as e:
            self.print_and_exit(e)
        return result

    # def evaluate(
    #         self, student_search_results_path: str, dataset_path: str) -> None:
    #     obj = Recall()
    #     obj.recall_at_k(student_search_results_path, dataset_path)
