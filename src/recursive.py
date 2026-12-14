from typing import List


class RecursiveCharacterTextSplitter:
    def __init__(self, max_chunk_size: int) -> None:
        if 0 < max_chunk_size <= 10000:
            self.chunk_size = max_chunk_size
        else:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 2000"
            )
        self.separators = [
            "\nclass",
            "\ndef",
            "\n\n",
            "\n",
            " ",
            ""
        ]

    def merge_splits(self, splits: List[str], separator: str) -> List[str]:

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

    def split_text(self, text: str, separators: List[str]):
        good_splits = []
        final_chunks = []
        new_separators = []
        separator = ""

        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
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
                    merged = self.merge_splits(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []
                if new_separators:
                    outer_chunks = self.split_text(split, new_separators)
                    final_chunks.extend(outer_chunks)
                else:
                    for i in range(0, len(split), self.chunk_size):
                        final_chunks.append(split[i: i + self.chunk_size])

        if good_splits:
            merged = self.merge_splits(good_splits, separator)
            final_chunks.extend(merged)

        return final_chunks

    def split_documents(self, documents):

        chunks = []
        for document in documents:
            index = 0
            text = document["page_content"]
            file_path = document["metadata"]["file_path"]

            chunks_document = self.split_text(text, self.separators)
            for chunk in chunks_document:

                metadata = {"file_path": file_path}

                found = text.find(chunk, index)
                if found != -1:
                    metadata["first_character_index"] = found
                    index = found + len(chunk)

                chunks.append({
                    "page_content": chunk,
                    "metadata": metadata
                })
        return chunks
