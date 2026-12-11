class SlidingWindow:

    def __init__(self, chunk_size):
        self.chunk_size = chunk_size

    def split_text(self, chunk_size, text, file_path):
        chunks = []
        i = 0

        while i < len(text):
            end = min(i + chunk_size, len(text))

            if end < len(text) and not text[end - 1].isspace():
                temp_end = end
                while temp_end > i and not text[temp_end - 1].isspace():
                    temp_end -= 1

                if temp_end > i:
                    end = temp_end

            chunk = text[i:end]
            chunks.append({
                "page_content": chunk,
                "metadata": {"file_path": file_path, "start_index": i}
            })

            i = end

        return chunks

    def split_documents(self, documents):
        chunks = []
        for document in documents:
            chunks.extend(self.split_text(self.chunk_size, document["page_content"], document["metadata"]["file_path"]))

        return chunks
