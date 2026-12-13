# ragforge-pdf

Automated PDF text extraction, Markdown formatting, recursive text splitting, and SentenceTransformer embeddings in a single Python package.

## Installation

```bash
pip install ragforge-pdf
```

## Quick Start

### Option 1: One-Line Function
```python
from ragforge_pdf import embed_pdf

data = embed_pdf("sample.pdf")
print(data[0]["text"])
print(len(data[0]["embedding"]))
```

### Option 2: Reusable Processor (Best for Multiple Files or Web Uploads)
```python
from ragforge_pdf import RAGProcessor

rag = RAGProcessor(model_name="all-MiniLM-L6-v2", chunk_size=500, chunk_overlap=50)

# From a file path
results = rag.process_pdf("document.pdf")

# Or directly from uploaded file bytes (FastAPI / Streamlit)
with open("document.pdf", "rb") as f:
    results = rag.process_pdf(f.read(), filename="document.pdf")
```

## Output Format

Each item in the returned list is a dict:

```python
{
    "id": "document.pdf_chunk_0",   # stable per-chunk id
    "text": "...",                  # the chunk text
    "embedding": [0.01, -0.23, ...],# list[float], 384 dims for all-MiniLM-L6-v2
    "source": "document.pdf",       # file path, or `filename` when passing bytes
}
```

## Markdown vs. plain text

Markdown extraction (headings, tables, bold) is handled by
[`pymupdf4llm`](https://pypi.org/project/pymupdf4llm/), which is installed
automatically. If it is unavailable — for example when `pymupdf` and
`pymupdf4llm` versions do not match — the pipeline emits a `RuntimeWarning` and
falls back to plain-text extraction instead of failing.

To skip Markdown and use plain text directly (faster, no layout analysis):

```python
data = embed_pdf("sample.pdf", markdown=False)
# or
rag = RAGProcessor(markdown=False)
```

## Changelog

### 0.2.0
- **Fixed** `AssertionError` from `page.get_text("markdown")`. PyMuPDF's
  `get_text()` never supported a `"markdown"` option, so every call to
  `embed_pdf` / `process_pdf` crashed. Markdown is now produced with
  `pymupdf4llm.to_markdown()`.
- Added `pymupdf4llm` as a dependency, with a plain-text fallback.
- Added the `markdown=` option to `embed_pdf` and `RAGProcessor`.
- Fixed `TypeError` on Python 3.9/3.10 caused by `str | bytes` annotations
  being evaluated at runtime.
- The PDF document handle is now always closed, even if extraction raises.
