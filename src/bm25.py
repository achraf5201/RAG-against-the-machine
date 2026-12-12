from collections import defaultdict
import json
import re


class Bm25:
    def __init__(self):
        self.k = 1.5
        self.b = 0.75
        # self.number_of_documents = len(chunks)
        self.number_of_documents_term = 0 #
        self.document_length = 0 # []
        self.average_documents_length = 0 #

    @staticmethod
    def split(chunks):
        splits = []
        for chunk in chunks:
            splits.extend(re.findall(r'[A-Za-z_]+', chunk))
        return splits

    def index(self, splits):
        self.vocab = defaultdict(dict)
        for index, line in enumerate(splits):
            for word in line:
                self.vocab[word][index] = line.count(word)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(dict(self.vocab), f, indent=4)

    def load_vocab(self, path):
        with open(path, "r") as f:
            self.vocab = json.load(f)

    def _tf(self):
        pass

    def _idf(self):
        pass

    def _doc_len(self):
        pass

    def retrieve(self, query, k):
        for term in query:
            if term in self.vocab:
                print(term)
