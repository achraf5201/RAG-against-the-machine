from typing import List


class RecursiveCharacterTextSplitter:
    def __init__(
        self,
        chunk_size=15,
        chunk_overlap=5,
        separators=None,
        add_start_index=False
    ):
        if 1 <= chunk_size <= 100000:
            self.chunk_size = chunk_size
        else:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 100000"
            )

        if 0 <= chunk_overlap < chunk_size:
            self.chunk_overlap = chunk_overlap
        else:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_overlap must be >= 0 and < chunk_size"
            )

        if separators is None or separators == []:
            self.separators = [
                "\nclass ",
                "\ndef ",
                "\n\n",
                "\n",
                " ",
                ""
            ]
        else:
            if (
                isinstance(separators, list)
                and all(isinstance(s, str) for s in separators)
            ):
                self.separators = separators
            else:
                raise ValueError(
                    "[ERROR] CHUNKING ERROR: "
                    "separators must be a list of strings"
                )

        self.add_start_index = add_start_index

    def _merge_splits(
        self, splits: List[str], separator: str
    ) -> List[str]:
        if splits == []:
            return []

        doc = []
        total_length = 0
        string = ""

        for split in splits:
            if split == "":
                continue

            sep_len = len(separator) if string else 0
            new_length = len(split) + sep_len + total_length

            if new_length <= self.chunk_size:

                if string:
                    string += separator
                string += split
                total_length = new_length

            else:
                if string:
                    doc.append(string)

                content = ""
                overlaped = string[max(0, len(string) - self.chunk_overlap):]

                if separator and separator in overlaped:
                    garbage, sep, content = overlaped.partition(separator)
                elif not separator:
                    content = overlaped

                if content and (len(content) + len(separator) + len(split) <= self.chunk_size):
                    string = content + separator + split
                else:
                    string = split

                total_length = len(string)

        if string:
            doc.append(string)

        return doc

    def _split_text(
        self, text: str, separators: List[str]
    ) -> List[str]:

        if not text:
            return []

        final_chunks = []
        good_splits = []
        separator = ""
        new_separator = []

        for i, sep in enumerate(self.separators):
            if sep == "" or sep in text:
                separator = sep
                new_separator = self.separators[i + 1:]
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
                    merged = self._merge_splits(
                        good_splits, separator
                    )
                    final_chunks.extend(merged)
                    good_splits = []

                if new_separator:
                    outer_chunks = self._split_text(
                        split, new_separator
                    )
                    final_chunks.extend(outer_chunks)
                else:
                    final_chunks.append(split)

        if good_splits:
            merged = self._merge_splits(
                good_splits, separator
            )
            final_chunks.extend(merged)
        return final_chunks

    def split_text(self, text: str) -> list[str]:
        if not text:
            return []
        chunks = self._split_text(
            text,
            self.separators
        )
        chunks = [chunk for chunk in chunks if chunk.strip()]
        return chunks

    def split_documents(self, documents) -> List[dict]:
        chunks = []

        for document in documents:
            text = document["page_content"]
            file_path = document["metadata"]["file_path"]

            index = 0
            previous_chunk_len = 0

            for chunk in self.split_text(text):
                metadata = {"file_path": file_path}

                if self.add_start_index:
                    offset = index + previous_chunk_len - self.chunk_overlap
                    found = text.find(chunk, max(0, offset))
                    if found != -1:
                        index = found
                        previous_chunk_len = len(chunk)
                    metadata["start_index"] = found

                chunks.append({"page_content": chunk, "metadata": metadata})

        return chunks
