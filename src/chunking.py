"""Split source documents into overlapping, character-indexed chunks."""

from langchain_core.documents import Document
from src.recursive import RecursiveCharacterTextSplitter
from src.sliding import SlidingWindow
from pathlib import Path
from typing import List, Optional, cast
from src.models import MinimalSource


class Chunking:
    def __init__(self, path: Path, max_chunk_size):
        self.chunks = []
        self.max_chunk_size = max_chunk_size
        self.path = path

    def load_documents(self, extension: str) -> List[Document]:

        documents = []

        for filename in self.path.rglob(extension):
            with open(filename, encoding="utf-8") as f:
                content = f.read()

            documents.append(
                {
                    "page_content": content,
                    "metadata": {"file_path": str(filename)},
                }
            )
        return documents

    def chunking(self, extention):

        if extention == "*.py":
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.max_chunk_size,
                chunk_overlap=self.max_chunk_size // 10,
                add_start_index=True,
            )
        elif extention in ["*.md", "*.txt"]:
            text_splitter = SlidingWindow(self.max_chunk_size)

        for chunk in text_splitter.split_documents(self.load_documents(extention)):
            print(chunk)
            metadata = chunk["metadata"]
            start = metadata.pop("start_index")
            metadata["first_character_index"] = start
            metadata["last_character_index"] = start + len(chunk["page_content"])
            self.chunks.append(chunk)

    def chunking_python(self):
        self.chunking("*.py")

    def chunking_markdown(self):
        self.chunking("*.md")

    def chunking_text(self):
        self.chunking("*.txt")
