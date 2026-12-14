from typing import List


class RecursiveCharacterTextSplitter:

    def __init__(self, chunk_size=100):

        if 1 <= chunk_size <= 2000:
            self.chunk_size = chunk_size
        else:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 2000"
            )

        self.separators = [
            "\nclass ",
            "\ndef ",
            "\n\n",
            "\n",
            " ",
            ""
        ]

    def _merge_splits(
        self, splits: List[str], separator: str
    ) -> List[str]:

        chunks = []
        current = ""

        for split in splits:
            if split == "":
                continue
            candidate = current + (separator if current else "") + split

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = split

        if current:
            chunks.append(current)
        return chunks

    def _split_text(
        self, text: str, separators: List[str]
    ) -> List[str]:

        separator = ""
        new_separators = []
        final_chunks = []
        good_splits = []

        for i, sep in enumerate(separators):
            if sep in text or sep == "":
                separator = sep
                new_separators = separators[i + 1:]
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        for split in splits:
            if len(split) <= self.chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged = self._merge_splits(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []
                if new_separators:
                    outer_chunks = self._split_text(split, new_separators)
                    final_chunks.extend(outer_chunks)
                else:
                    for i in range(0, len(split), self.chunk_size):
                        final_chunks.append(split[i: i + self.chunk_size])

        if good_splits:
            merged = self._merge_splits(good_splits, separator)
            final_chunks.extend(merged)
        return final_chunks

    def split_text(self, text: str) -> List[str]:
        if not text:
            return []
        chunks = self._split_text(
            text,
            self.separators
        )

        return [
            chunk for chunk in chunks
            if chunk.strip()
        ]

    def split_documents(self, documents) -> List[dict]:

        chunks = []

        for document in documents:

            text = document["page_content"]
            file_path = document["metadata"]["file_path"]

            index = 0

            for chunk in self.split_text(text):

                metadata = {
                    "file_path": file_path
                }

                found = text.find(chunk, index)

                metadata["start_index"] = found

                if found != -1:
                    index = found + len(chunk)

                chunks.append({
                    "page_content": chunk,
                    "metadata": metadata
                })

        return chunks
