"""Retrieval-augmented generation pipeline: index, search, answer."""

import json
import re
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
    StudentSearchResultsAndAnswer,
    MinimalAnswer
)
from tqdm import tqdm
from src.own_recall import Recall

# Score multiplier for documentation pages on questions not about code.
DOCS_BOOST = 1.4
CODE_QUERY = re.compile(r"\w_\w|\w\(|`|\b(function|method)\b")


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
        self.output_metadata = self.dir_path / "metadata.json"
        self.output_search = self.output / "search.json"
        self.output_answer = self.output / "answer.json"
        self.flag = 1
        self.chunk_metadata: List[Dict[str, Any]] = []
        self.docs_weights: List[float] = []

    def index(self, max_chunk_size: int = 2000) -> None:
        """Chunk the raw files, build the BM25 index and save it.

        Python, Markdown and text files under ``data/raw`` are chunked.
        The index and the chunk metadata are saved in ``data/processed``.

        Args:
            max_chunk_size: Maximum chunk size in characters, between
                100 and 2000.

        Raises:
            SystemExit: On invalid input, if no chunk was found or if
                chunking, indexing or saving fails.
        """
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
                chunk["index_text"]
                for chunk in self.chunking.chunks
            ]
            chunk_metadata = [
                MinimalSource(**chunk["metadata"]).model_dump()
                for chunk in self.chunking.chunks
            ]
            if len(self.chunks) == 0:
                raise ValueError("No text chunks were found.")
        except ValidationError as e:
            Tools.print_and_exit(
                f"Validation Error: {e.errors()[0]['msg']} "
                f"{e.errors()[0]['loc']}")
        except BaseException as e:
            Tools.print_and_exit(f"Chunking Error: {e}")

        try:
            self.corpus_tokens = Tools.split(self.chunks)
            self.retriever.index(self.corpus_tokens)
            self.retriever.save(self.dir_path)
        except BaseException as e:
            Tools.print_and_exit(f"Indexing Error: {e}")

        try:
            with open(self.output_metadata, "w", encoding="utf-8") as f:
                json.dump(chunk_metadata, f, indent=4)
                print("file created", self.output_metadata)
        except BaseException as e:
            Tools.print_and_exit(f"File error in indexing: {e}")

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Retrieve the ``k`` best chunks for a query.

        The result is also written to ``data/output/search.json`` when
        :attr:`flag` is ``1``.

        Args:
            query: The question to search for.
            k: Number of chunks to retrieve (at least 1).

        Returns:
            The retrieved sources, best match first.

        Raises:
            SystemExit: On invalid ``k``, or if retrieval, validation or
                writing the output fails.
        """
        try:
            k = int(k)
            if k <= 0:
                raise ValueError(
                    "[ERROR] Invalid value for 'k': Must be 1 or greater."
                )
        except ValueError as e:
            Tools.print_and_exit(e)
        try:
            if not self.chunk_metadata:
                # Load once and reuse for every question of a dataset.
                self.chunk_metadata = Tools._load_metadata(
                    self.dir_path / "metadata.json")
                self.retriever.load_index(self.dir_path)
                self.docs_weights = [
                    DOCS_BOOST
                    if c["file_path"].endswith(".md")
                    and "/docs/" in c["file_path"] else 1.0
                    for c in self.chunk_metadata
                ]
            chunks = self.chunk_metadata
            query_token = Tools.tokenize(query)
            weights = (None if CODE_QUERY.search(query)
                       else self.docs_weights)
            results = self.retriever.retrieve(
                query_token, min(k, len(chunks)), weights)
        except BaseException as e:
            Tools.print_and_exit(f"Retrieving Error: {e}")
        try:
            retrieved_chunks = []
            for index, score in results:
                chunk = chunks[index]
                minimal_source = MinimalSource(**chunk)
                retrieved_chunks.append(minimal_source)
            student_search: Dict[str, Any] = {
                "question_id": str(uuid.uuid4()),
                "question": query,
                "retrieved_sources": retrieved_chunks,
            }
            minimal_search = MinimalSearchResults(**student_search)
            search = StudentSearchResults(search_results=[minimal_search], k=k)
        except ValidationError as e:
            Tools.print_and_exit(
                f"Validation Error: {e.errors()[0]['msg']} "
                f"{e.errors()[0]['loc']}")
        if self.flag == 1:
            try:
                with open(self.output_search, "w") as f:
                    json.dump(search.model_dump(), f, indent=4)
                    print("file created", self.output_search)
            except BaseException as e:
                Tools.print_and_exit(f"File Error in searching: {e}")
        return retrieved_chunks

    def search_dataset(
        self, dataset_path: str, k: int, save_directory: str
    ) -> None:
        """Search every question of a dataset and save the results.

        The results are written to
        ``<save_directory>/<dataset name>_search_results.json``.

        Args:
            dataset_path: Path to a JSON file with a ``rag_questions``
                list.
            k: Number of chunks to retrieve per question (at least 1).
            save_directory: Directory where the results are saved. It is
                created if missing.

        Raises:
            SystemExit: On invalid ``k``, or if reading, searching or
                writing fails.
        """
        try:
            if k <= 0:
                raise ValueError(
                    "[ERROR] Invalid value for 'top_k': Must be 1 or greater."
                )
        except ValueError as e:
            Tools.print_and_exit(e)
        self.flag = 0
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)

        try:
            with open(dataset_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except BaseException as e:
            Tools.print_and_exit(f"Error opening file of dataset: {e}")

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
                print("file created", save_path)
        except ValidationError as e:
            Tools.print_and_exit(
                f"Validation Error: {e.errors()[0]['msg']} "
                f"{e.errors()[0]['loc']}")
        except BaseException as e:
            Tools.print_and_exit(e)

    def answer(self, query: str, k: int) -> str:
        """Answer a question from the last saved search results.

        Reads ``data/output/search.json``, loads the text of the
        retrieved chunks, generates an answer with :class:`QwenChat` and
        writes ``data/output/answer.json``.

        Args:
            query: The question to answer.
            k: Number of sources requested, stored in the output.

        Returns:
            The search results enriched with the generated answer.

        Raises:
            ValueError: If no context could be loaded.
            SystemExit: If ``search.json`` cannot be read.
        """
        try:
            retrieved_sources = self.search(query, k)
            with open(self.output_search, "r") as f:
                search = json.load(f)
        except BaseException as e:
            Tools.print_and_exit(f"Error searching in answer: {e}")
        content = []
        try:
            for chunk in retrieved_sources:
                c = Tools.load_chunk_text(chunk.model_dump())
                content.append(c)
        except BaseException as e:
            Tools.print_and_exit(f"Error in loading chunk text {e}")
        try:
            if not content:
                raise ValueError(
                    "No context could be loaded for this question.")

            context = "\n\n".join(content)
            qwen = QwenChat()
            result = qwen.generate(context, query)

            search_results = []
            for s in search["search_results"]:
                s["answer"] = result
                search_results.append(s)
        except BaseException as e:
            Tools.print_and_exit(f"Error in generation {e}")
        try:
            student_search_and_answer = StudentSearchResultsAndAnswer(
                search_results=search_results, k=k
            )

            with open(self.output_answer, "w") as f:
                json.dump(student_search_and_answer.model_dump(), f, indent=4)
                print("file created", self.output_answer)
        except ValidationError as e:
            Tools.print_and_exit(
                f"Validation Error: {e.errors()[0]['msg']} "
                f"{e.errors()[0]['loc']}")
        except BaseException as e:
            Tools.print_and_exit(f"Error in file {e}")

        return result

    def answer_dataset(
            self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Generate answers for a saved set of search results.

        The answers are written to
        ``<save_directory>/answer_dataset.json``.

        Args:
            student_search_results_path: Path to a search-results JSON
                file (``StudentSearchResults`` format).
            save_directory: Directory where the answers are saved. It is
                created if missing.

        Raises:
            ValueError: If no context could be loaded for a question.
            SystemExit: If reading, validating, generating or writing
                fails.
        """
        answer_dataset_result = []

        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        try:
            with open(student_search_results_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                StudentSearchResults(**data)
        except ValidationError as e:
            Tools.print_and_exit(
                f"Validation Error: {e.errors()[0]['msg']} "
                f"{e.errors()[0]['loc']}")
        except BaseException as e:
            Tools.print_and_exit(f"Error load file in answer_dataset: {e}")
        try:
            qwen = QwenChat()
            for search in tqdm(data["search_results"]):
                contents = []
                for chunk_info in search["retrieved_sources"]:
                    try:
                        contents.append(Tools.load_chunk_text(chunk_info))
                    except BaseException as e:
                        print(f"Could not read {chunk_info['file_path']}: {e}")
                if not contents:
                    raise ValueError(
                        "No context could be loaded for this question.")

                context = "\n\n".join(contents)
                print("start generation")

                result: Any
                result = qwen.generate(context, search["question"])
                sources = [
                    MinimalSource(**chunk_info)
                    for chunk_info in search["retrieved_sources"]
                ]
                print("end generation")
                final_answer: Dict[str, Any] = {
                    "question_id": search["question_id"],
                    "question": search["question"],
                    "retrieved_sources": sources,
                    "answer": result,
                }
                answer_dataset_result.append(
                    MinimalAnswer(**final_answer))
            result = StudentSearchResultsAndAnswer(
                search_results=answer_dataset_result, k=10).model_dump()
            with open(
                path / "answer_dataset.json", "w", encoding="utf-8"
            ) as f:
                json.dump(result, f, indent=4)
        except ValidationError as e:
            Tools.print_and_exit(
                f"Validation Error: {e.errors()[0]['msg']} "
                f"{e.errors()[0]['loc']}")
        except BaseException as e:
            Tools.print_and_exit(f"Error in answer_datasets: {e}")

    def evaluate(
            self, student_search_results_path: str, dataset_path: str) -> None:
        """Print recall@k of saved search results against a dataset.

        Args:
            student_search_results_path: Path to the search-results JSON
                file.
            dataset_path: Path to the reference dataset JSON file.
        """
        obj = Recall()
        obj.recall_at_k(student_search_results_path, dataset_path)