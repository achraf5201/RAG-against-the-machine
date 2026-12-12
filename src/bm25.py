from collections import defaultdict
import json
import re


class Bm25:
    def __init__(self):
        self.k = 1.5
        self.b = 0.75
        self.number_of_documents = 0
        self.number_of_documents_term = 0 #
        self.document_length = 0 # []
        self.average_documents_length = 0 #
        self.vocab_file = "vocab.json"
        self.docs_len_file = "docs_len.json"

    @staticmethod
    def split(chunks):
        splits = []
        if len(chunks) == 1:
            return re.findall(r'[a-z_]+', chunks[0])

        for chunk in chunks:
            splits.append(re.findall(r'[a-z_]+', chunk))
        return splits

    def index(self, splits):
        self.vocab = defaultdict(dict)
        self.chunks_len = defaultdict(dict)
        total_length = 0
        for index, line in enumerate(splits):
            for word in line:
                self.vocab[word][index] = line.count(word)
            self.chunks_len[index] = len(line)
            print(len(line))
            total_length += len(line)
        average_documents_length = total_length / len(splits)
        print(average_documents_length, len(splits))

    def save(self, path):
        with open(path / self.vocab_file, "w") as f:
            json.dump(dict(self.vocab), f, indent=4)

        with open(path / self.docs_len_file, "w") as f:
            json.dump(dict(self.chunks_len), f, indent=4)

    def load_index(self, path):
        with open(path / self.vocab_file, "r") as f:
            self.vocab = json.load(f)

        with open(path / self.docs_len_file, "r") as f:
            self.documents_length = json.load(f)

    def _tf(self):
        pass

    def _idf(self):
        pass

    def _doc_len(self):
        pass

    def calculate(self, chunk, term_info) -> int:
        self.number_of_documents_term = 0
        self.number_of_documents = len(self.vocab)
        print(self.number_of_documents, self.number_of_documents_term)

    def retrieve(self, query, k):
        score = 0
        for chunk in self.documents_length:
            for term in query:
                if term in self.vocab.keys():
                    score += self.calculate(chunk, self.vocab[term])
