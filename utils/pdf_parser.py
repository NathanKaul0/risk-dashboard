import PyPDF2
import re

def extract_text(uploaded_file) -> str:
    reader = PyPDF2.PdfReader(uploaded_file)
    pages = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            pages.append(t)
    raw = " ".join(pages)
    # light cleanup
    raw = re.sub(r'\s+', ' ', raw)
    return raw.strip()

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping word chunks for future RAG use."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i: i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks