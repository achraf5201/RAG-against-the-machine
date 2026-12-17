"""A minimal BM25 index and retriever."""

from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Tuple
import json
import math


class Bm25:
    def __init__(self) -> None:
        """Set the BM25 parameters and the index file names."""
        self.k = 1.25
        self.b = 0.75
        self.vocab_file = "vocab.json"
        self.docs_len_file = "docs_len.json"

    # indexing
    def index(self, splits: List[List[str]]) -> None:
        stop_word = {
            "a", "an", "the", "are", "was", "were",
            "am", "be", "been", "being", "but", "of", "at", "by",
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
            "have", "has", "had", "no", "nor",
            "so", "than", "too", "very",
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
        with open(path / self.vocab_file, "w") as f:
            json.dump(self.vocab, f, indent=4)

        with open(path / self.docs_len_file, "w") as f:
            json.dump(self.documents_length, f, indent=4)

    # retrieving
    def load_index(self, path: Path) -> None:
        with open(path / self.vocab_file, "r") as f:
            self.vocab = json.load(f)

        with open(path / self.docs_len_file, "r") as f:
            self.documents_length = json.load(f)

    def _tf_and_len_n(self, term_frequency: int) -> float:
        return (
            term_frequency * (self.k + 1)) / (
                term_frequency + (self.k * self._length_normalization()))

    def _idf(self) -> float:
        return math.log(
            1 + ((
                self.number_of_documents - self.number_of_documents_term + 0.5
            ) / (self.number_of_documents_term + 0.5)))

    def _length_normalization(self) -> float:
        return (
            1 - self.b + (
                self.b * (self.document_length / self.average_length)))

    def calculate(
        self, index: int, chunk: int, term_info: Dict[Any, int]
    ) -> float:
        self.number_of_documents_term = len(term_info)
        term_frequency = term_info.get(str(index), 0)
        score_of_doc = self._idf() * self._tf_and_len_n(term_frequency)
        return score_of_doc

    def retrieve(self, query: List[str], k: int) -> List[Tuple[int, float]]:
        scores_bm25 = {}
        self.number_of_documents = len(self.documents_length)
        self.average_length = sum(
            self.documents_length) / self.number_of_documents
        for index, chunk in enumerate(self.documents_length):
            score_bm25: float = 0
            self.document_length = self.documents_length[index]

            for term in set(query):
                if term in self.vocab.keys():
                    score = self.calculate(
                        index, chunk, self.vocab[term])
                    score_bm25 += score
            scores_bm25[index] = score_bm25

        top_k = sorted(
            scores_bm25.items(), key=lambda item: item[1], reverse=True)[:k]
        return top_k
