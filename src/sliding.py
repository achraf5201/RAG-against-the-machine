class SlidingWindow:

    def __init__(self, max_chunk_size):
        if 0 < max_chunk_size <= 10000:
            self.chunk_size = max_chunk_size
        else:
            raise ValueError(
                "[ERROR] CHUNKING ERROR: "
                "chunk_size must be >= 1 and <= 2000"
            )

    def split_text(self, chunk_size, text, file_path):
        chunks = []
        i = 0

        while i < len(text):
            end = min(len(text), i + chunk_size)

            if end < len(text) and not text[end - 1].isspace():
                temp_end = end
                while temp_end > i and not text[temp_end - 1].isspace():
                    temp_end -= 1
                if temp_end > i:
                    end = temp_end

            chunk = text[i:end]

            chunks.append({
                "page_content": chunk,
                "metadata": {
                    "file_path": file_path,
                    "first_character_index": i
                }
            })
            i = end
        return chunks

    def split_documents(self, documents):
        chunks = []
        for document in documents:
            chunks.extend(self.split_text(
                self.chunk_size, document["page_content"],
                document["metadata"]["file_path"])
            )

        return chunks
