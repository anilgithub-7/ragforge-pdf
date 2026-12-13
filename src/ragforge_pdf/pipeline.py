from __future__ import annotations

import warnings
from typing import Union

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

PDFSource = Union[str, bytes]


def _extract_markdown(doc: "pymupdf.Document") -> str:
    """Extract Markdown from an open PyMuPDF document.

    PyMuPDF's ``Page.get_text()`` has no "markdown" option; Markdown
    extraction lives in the companion ``pymupdf4llm`` package. If it is
    unavailable (not installed, or pinned to a different PyMuPDF version),
    fall back to plain-text extraction so the pipeline still works.
    """
    try:
        import pymupdf4llm
    except ImportError as exc:  # not installed, or PyMuPDF version mismatch
        warnings.warn(
            "pymupdf4llm is unavailable (%s); falling back to plain-text "
            "extraction. Install matching versions with "
            "`pip install --upgrade pymupdf4llm` for Markdown output." % exc,
            RuntimeWarning,
            stacklevel=3,
        )
        return _extract_text(doc)

    return pymupdf4llm.to_markdown(doc)


def _extract_text(doc: "pymupdf.Document") -> str:
    return "\n\n".join(page.get_text("text") for page in doc)


class RAGProcessor:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        markdown: bool = True,
    ):
        self.model = SentenceTransformer(model_name)
        self.markdown = markdown
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def process_pdf(
        self,
        pdf_source: PDFSource,
        filename: str = "uploaded.pdf",
    ) -> list[dict]:
        if isinstance(pdf_source, (bytes, bytearray)):
            doc = pymupdf.open(stream=bytes(pdf_source), filetype="pdf")
            source_name = filename
        else:
            doc = pymupdf.open(pdf_source)
            source_name = str(pdf_source)

        try:
            text = _extract_markdown(doc) if self.markdown else _extract_text(doc)
        finally:
            doc.close()

        chunks = self.splitter.split_text(text)
        if not chunks:
            return []

        embeddings = self.model.encode(chunks).tolist()

        return [
            {
                "id": f"{source_name}_chunk_{i}",
                "text": chunk,
                "embedding": embedding,
                "source": source_name,
            }
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]


def embed_pdf(
    pdf_source: PDFSource,
    filename: str = "uploaded.pdf",
    model_name: str = "all-MiniLM-L6-v2",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    markdown: bool = True,
) -> list[dict]:
    """One-line helper function to extract, split, and embed a PDF."""
    processor = RAGProcessor(
        model_name=model_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        markdown=markdown,
    )
    return processor.process_pdf(pdf_source, filename=filename)
