"""A minimal BM25 index and retriever."""

from collections import Counter, defaultdict
from pathlib import Path
import heapq
from typing import Any, DefaultDict, Dict, List, Optional, Tuple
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
            "just", "also", "only",
            "how", "when", "where", "why", "there"
        }
        self.vocab: DefaultDict[str, Dict[Any, int]] = defaultdict(dict)
        self.documents_length = []

        for index, line in enumerate(splits):
            counts = Counter(t for t in line if t not in stop_word)
            for token, count in counts.items():
                self.vocab[token][index] = count
            self.documents_length.append(sum(counts.values()))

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

    def retrieve(
        self, query: List[str], k: int,
        weights: Optional[List[float]] = None,
    ) -> List[Tuple[int, float]]:
        """Rank documents for a query and return the best ones.

        Args:
            query: The tokenized query.
            k: Number of documents to return.
            weights: Optional score multiplier for each document.

        Returns:
            Up to ``k`` pairs ``(document_index, score)`` sorted by
            decreasing score.
        """
        total = len(self.documents_length)
        average = sum(self.documents_length) / total
        scores = [0.0] * total
        # Only the documents containing a query term need scoring.
        for term in set(query):
            postings = self.vocab.get(term, {})
            idf = math.log(
                1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc, count in postings.items():
                i = int(doc)
                norm = (1 - self.b
                        + self.b * self.documents_length[i] / average)
                scores[i] += (idf * count * (self.k + 1)
                              / (count + self.k * norm))
        if weights:
            scores = [score * w for score, w in zip(scores, weights)]
        return heapq.nlargest(
            k, enumerate(scores), key=lambda item: item[1])