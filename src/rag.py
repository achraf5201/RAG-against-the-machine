"""Retrieval-augmented generation pipeline: index, search, answer."""

import json
import uuid
from pydantic import ValidationError
from typing import Any, Dict, List
from pathlib import Path
from src.chunking import Chunking
from src.bm25 import Bm25
from src.tool import Tools
from src.answer import QwenChat
from src.models import (
    StudentSearchResults,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResultsAndAnswer
)
from tqdm import tqdm
from src.own_recall import Recall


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
        self.retriever = Bm25()
        self.dir_path = Path("data/processed")
        self.dir_path.mkdir(parents=True, exist_ok=True)
        self.raw_dir = Path("data/raw")
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.output = Path("data/output")
        self.output.mkdir(parents=True, exist_ok=True)
        self.output_search = self.output / "search.json"
        self.flag = 1

    def index(self, max_chunk_size: int = 2000) -> None:
        try:
            max_chunk_size = int(max_chunk_size)
            if max_chunk_size > 2000 or max_chunk_size < 100:
                raise ValueError(
                    "max_chunk_size must be greater than 100 "
                    "and less than 2000"
                )
        except ValueError as e:
            Tools.print_and_exit(e)
        try:
            self.chunking = Chunking(Path(self.raw_dir), max_chunk_size)
            self.chunking.chunking_python()
            self.chunking.chunking_markdown()
            self.chunking.chunking_text()
            self.chunks = [
                chunk["page_content"].lower()
                for chunk in self.chunking.chunks]
            chunk_metadata = [
                chunk["metadata"] for chunk in self.chunking.chunks]
            if len(self.chunks) == 0:
                raise ValueError("No text chunks were found.")
        except BaseException as e:
            Tools.print_and_exit(f"Chunking Error: {e}")

        try:
            self.corpus_tokens = Tools.split(self.chunks)
            self.retriever.index(self.corpus_tokens)
            self.retriever.save(self.dir_path)
        except BaseException as e:
            Tools.print_and_exit(f"Indexing Error: {e}")

        try:
            with open(
                self.dir_path / "metadata.json", "w", encoding="utf-8"
            ) as f:
                json.dump(chunk_metadata, f, indent=4)
        except BaseException as e:
            Tools.print_and_exit(f"File error in indexing: {e}")

    def search(self, query: str, k: int) -> List[Dict[str, Any]]:
        try:
            k = int(k)
            if k <= 0:
                raise ValueError(
                    "[ERROR] Invalid value for 'k': Must be 1 or greater.")
        except ValueError as e:
            Tools.print_and_exit(e)
        try:
            chunks = Tools._load_metadata(self.dir_path / "metadata.json")
            self.retriever.load_index(self.dir_path)
            query_token = Tools.split([query.lower()])
            results = self.retriever.retrieve(query_token, min(k, len(chunks)))
        except BaseException as e:
            Tools.print_and_exit(f"Retrieving Error: {e}")
        try:
            retrieved_chunks = []
            for index, score in results:
                chunk = chunks[index]
                minimal_source = MinimalSource(**chunk)
                retrieved_chunks.append(minimal_source)
            student_search = {
                "question_id": str(uuid.uuid4()),
                "question": query,
                "retrieved_sources": retrieved_chunks
            }
            minimal_search = MinimalSearchResults(**student_search)
            search = StudentSearchResults(search_results=[minimal_search], k=k)
        except ValidationError as e:
            Tools.print_and_exit("Validation Error:", e.errors()[0]["msg"])
        if self.flag == 1:
            try:
                with open(self.output_search, "w") as f:
                    json.dump(search.model_dump(), f, indent=4)
                    print("file craeted")
            except BaseException as e:
                Tools.print_and_exit(f"File Error in searching: {e}")
        return retrieved_chunks

    def search_dataset(
            self, dataset_path: str, k: int, save_directory: str) -> Dict:
        try:
            if k <= 0:
                raise ValueError(
                    "[ERROR] Invalid value for 'top_k': Must be 1 or greater.")
        except ValueError as e:
            Tools.print_and_exit(e)
        self.flag = 0
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)

        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except BaseException as e:
            Tools.print_and_exit(e)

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
            Tools.print_and_exit(e)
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
            Tools.print_and_exit(e)
        # return result

    def answer(self, query: str, k: int):
        try:
            retrieved_chunks = self.search(query, k)
        except BaseException as e:
            Tools.print_and_exit(f"Error in answer: {e}")
        content = []

        for chunk in retrieved_chunks:
            c = Tools.load_chunk_text(chunk.model_dump())
            content.append(c)
        context = "\n\n".join(content)
        qwen = QwenChat()
        result = qwen.generate(context, query)

        l

        return result

    def evaluate(
            self, student_search_results_path: str, dataset_path: str) -> None:
        obj = Recall()
        obj.recall_at_k(student_search_results_path, dataset_path)
