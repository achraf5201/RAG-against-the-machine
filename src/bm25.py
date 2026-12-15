"""A minimal BM25 index and retriever."""

from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Tuple
import json
import math


class Bm25:
    """BM25 ranking over a corpus of tokenized documents.

    Attributes:
        k: Term-frequency saturation parameter (``k1``).
        b: Length-normalization parameter.
        vocab_file: File name used to save the inverted index.
        docs_len_file: File name used to save the document lengths.
        vocab: Inverted index mapping a term to ``{doc_index: count}``.
        documents_length: Number of tokens of each document.
    """

    def __init__(self) -> None:
        """Set the BM25 parameters and the index file names."""
        self.k = 1.25
        self.b = 0.75
        self.vocab_file = "vocab.json"
        self.docs_len_file = "docs_len.json"

    # indexing
    def index(self, splits: List[List[str]]) -> None:
        """Build the inverted index from tokenized documents.

        Stop words are not indexed.

        Args:
            splits: One list of tokens per document.
        """
        stop_word = {
            "a", "an", "the", "is", "are", "was", "were",
            "am", "be", "been", "being",
            "and", "or", "but", "if",
            "of", "at", "by", "for", "with",
            "about", "against", "between",
            "into", "through", "during",
            "before", "after", "above", "below",
            "to", "from", "in", "on", "off",
            "over", "under", "up", "down",
            "it", "its", "this", "that", "these", "those",
            "i", "me", "my", "we", "our",
            "you", "your", "he", "she", "they",
            "them", "his", "her", "their",
            "what", "which", "who", "whom",
            "can", "could", "will", "would",
            "shall", "should", "may", "might",
            "do", "does", "did", "doing",
            "have", "has", "had",
            "not", "no", "nor",
            "as", "so", "than", "too", "very",
            "just", "also", "only"
        }
        self.vocab: DefaultDict[str, Dict[Any, int]] = defaultdict(dict)
        self.documents_length: List[int] = []

        for index, line in enumerate(splits):
            for token in line:
                if token in stop_word:
                    continue
                self.vocab[token][index] = line.count(token)
            self.documents_length.append(len(line))

    def save(self, path: Path) -> None:
        """Save the index to disk as JSON.

        Args:
            path: Directory where the index files are written.
        """
        with open(path / self.vocab_file, "w") as f:
            json.dump(self.vocab, f, indent=4)

        with open(path / self.docs_len_file, "w") as f:
            json.dump(self.documents_length, f, indent=4)

    # retrieving
    def load_index(self, path: Path) -> None:
        """Load a previously saved index.

        Args:
            path: Directory containing the index files.
        """
        with open(path / self.vocab_file, "r") as f:
            self.vocab = json.load(f)

        with open(path / self.docs_len_file, "r") as f:
            self.documents_length = json.load(f)

    def _tf_and_len_n(self, term_frequency: int) -> float:
        """Compute the saturated, length-normalized term frequency.

        Args:
            term_frequency: Occurrences of the term in the document.

        Returns:
            The term-frequency component of the BM25 score.
        """
        return (
            term_frequency * (self.k + 1)) / (
                term_frequency + (self.k * self._length_normalization()))

    def _idf(self) -> float:
        """Compute the inverse document frequency of the current term.

        Returns:
            The IDF value for the term being scored.
        """
        return math.log(
            1 + ((
                self.number_of_documents - self.number_of_documents_term + 0.5
            ) / (self.number_of_documents_term + 0.5)))

    def _length_normalization(self) -> float:
        """Compute the length-normalization factor of the current document.

        Returns:
            ``1 - b + b * (document length / average length)``.
        """
        return (
            1 - self.b + (
                self.b * (self.document_length / self.average_length)))

    def calculate(
        self, index: int, chunk: int, term_info: Dict[Any, int]
    ) -> float:
        """Score one document for one query term.

        Args:
            index: Index of the document.
            chunk: Length of the document (unused, kept for compatibility).
            term_info: Postings of the term, ``{doc_index: count}``.

        Returns:
            The BM25 contribution of the term to the document score.
        """
        self.number_of_documents_term = len(term_info)
        term_frequency = term_info.get(str(index), 0)
        score_of_doc = self._idf() * self._tf_and_len_n(term_frequency)
        return score_of_doc

    def retrieve(self, query: List[str], k: int) -> List[Tuple[int, float]]:
        """Rank all documents for a query and return the best ones.

        Args:
            query: The tokenized query.
            k: Number of documents to return.

        Returns:
            Up to ``k`` pairs ``(document_index, score)`` sorted by
            decreasing score.
        """
        scores_bm25: Dict[int, float] = {}
        self.number_of_documents = len(self.documents_length)
        self.average_length = sum(
            self.documents_length) / self.number_of_documents
        for index, chunk in enumerate(self.documents_length):
            score_bm25: float = 0
            self.document_length = self.documents_length[index]

            for term in set(query):
                if term in self.vocab.keys():
                    score_bm25 += self.calculate(
                        index, chunk, self.vocab[term])
            scores_bm25[index] = score_bm25

        top_k = sorted(
            scores_bm25.items(), key=lambda item: item[1], reverse=True)[:k]
        return top_k
