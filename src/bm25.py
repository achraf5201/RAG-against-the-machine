"""Okapi BM25 ranking over pre-tokenised chunks."""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

TOKEN_RE = re.compile(r"[a-z0-9_]+")


class Bm25:
    """BM25 retriever backed by an inverted index saved as JSON.

    Attributes:
        k1: Term-frequency saturation parameter.
        b: Document-length normalisation parameter.
        vocab: Inverted index ``term -> {chunk_id: term_frequency}``.
        chunks_len: Number of tokens of every chunk, indexed by chunk id.
        number_of_documents: Number of indexed chunks (N).
        average_documents_length: Mean number of tokens per chunk.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: Dict[str, Dict[int, int]] = {}
        self.chunks_len: List[int] = []
        self.number_of_documents = 0
        self.average_documents_length = 0.0
        self.vocab_file = "vocab.json"
        self.docs_len_file = "docs_len.json"

    # ------------------------------------------------------------ tokens
    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Return a flat list of tokens (use this for a query)."""
        return TOKEN_RE.findall(text.lower())

    @staticmethod
    def split(chunks: List[str]) -> List[List[str]]:
        """Return one token list per chunk (use this for the corpus).

        Always a list of lists, even when there is a single chunk.
        """
        return [Bm25.tokenize(chunk) for chunk in chunks]

    # ---------------------------------------------------------- indexing
    def _update_stats(self) -> None:
        self.number_of_documents = len(self.chunks_len)
        if self.number_of_documents:
            self.average_documents_length = (
                sum(self.chunks_len) / self.number_of_documents
            )
        else:
            self.average_documents_length = 0.0

    def index(self, splits: List[List[str]]) -> None:
        """Build the inverted index from tokenised chunks."""
        vocab: Dict[str, Dict[int, int]] = defaultdict(dict)
        chunks_len: List[int] = []

        for chunk_id, tokens in enumerate(splits):
            for term, tf in Counter(tokens).items():
                vocab[term][chunk_id] = tf
            chunks_len.append(len(tokens))

        self.vocab = dict(vocab)
        self.chunks_len = chunks_len
        self._update_stats()

    def save(self, path: Path) -> None:
        """Write the index to ``path`` (a directory)."""
        path = Path(path)
        with open(path / self.vocab_file, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)

        with open(path / self.docs_len_file, "w", encoding="utf-8") as f:
            json.dump(self.chunks_len, f)

    def load_index(self, path: Path) -> None:
        """Load an index written by :meth:`save`."""
        path = Path(path)
        with open(path / self.vocab_file, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # JSON turns the integer chunk ids into strings: convert them back.
        self.vocab = {
            term: {int(chunk_id): tf for chunk_id, tf in postings.items()}
            for term, postings in raw.items()
        }

        with open(path / self.docs_len_file, "r", encoding="utf-8") as f:
            self.chunks_len = json.load(f)

        self._update_stats()

    # ----------------------------------------------------------- scoring
    def _idf(self, term: str) -> float:
        """Inverse document frequency (never negative)."""
        n = len(self.vocab.get(term, ()))
        total = self.number_of_documents
        return math.log(1 + (total - n + 0.5) / (n + 0.5))

    def _tf(self, tf: int, doc_len: int) -> float:
        """Saturated, length-normalised term frequency."""
        avg = self.average_documents_length or 1.0
        norm = 1 - self.b + self.b * doc_len / avg
        return tf * (self.k1 + 1) / (tf + self.k1 * norm)

    def retrieve(self, query: List[str], k: int) -> List[Tuple[int, float]]:
        """Return the ``k`` best ``(chunk_id, score)`` pairs, best first.

        Args:
            query: Flat list of query tokens (see :meth:`tokenize`).
            k: Number of results wanted.
        """
        if not self.number_of_documents:
            raise ValueError("The index is empty or has not been loaded.")

        scores: Dict[int, float] = defaultdict(float)

        for term in set(query):
            postings = self.vocab.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for chunk_id, tf in postings.items():
                scores[chunk_id] += idf * self._tf(
                    tf, self.chunks_len[chunk_id]
                )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]