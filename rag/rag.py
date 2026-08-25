"""
Phase 3 - Local RAG: ingest documents, chunk, embed with nomic-embed-text,
store in ChromaDB, retrieve relevant chunks, and generate grounded answers
using qwen2.5:7b.

Install:  pip install chromadb pypdf python-docx requests

Usage:
  1. Drop your PDFs / .docx / .txt files into a folder called "documents"
     (created automatically next to this script on first run).
  2. Run:  python rag.py
     -> This indexes all documents in "documents/" into a local ChromaDB
        store (persisted in "chroma_db/" so you don't need to re-index
        every run).
  3. It then drops you into an interactive Q&A loop. Type a question,
     get a grounded answer with source citations. Type "exit" to quit.
"""

import os
import glob
import requests
import chromadb
from pypdf import PdfReader
from docx import Document as DocxDocument

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "qwen2.5:7b"

DOCS_DIR = "rag/documents"
DB_DIR = "rag/chroma_db"
COLLECTION_NAME = "workbench_docs"

CHUNK_WORDS = 400
CHUNK_OVERLAP = 50
TOP_K = 2


# ---------- Step 1-2: document extraction ----------

def extract_text_pdf(path: str) -> list[tuple[str, int]]:
    """Returns list of (page_text, page_number)."""
    reader = PdfReader(path)
    return [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]


def extract_text_docx(path: str) -> list[tuple[str, int]]:
    doc = DocxDocument(path)

    parts = []

    # Extract normal paragraphs
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    # Extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    row_text.append(cell_text)

            if row_text:
                parts.append(" | ".join(row_text))

    full_text = "\n".join(parts)

    return [(full_text, 1)]


def extract_text_txt(path: str) -> list[tuple[str, int]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(f.read(), 1)]


def load_documents(docs_dir: str) -> list[dict]:
    """Returns list of {source, page, text} for every file in docs_dir."""
    results = []
    paths = glob.glob(os.path.join(docs_dir, "*"))
    for path in paths:
        filename = os.path.basename(path)
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".pdf":
                pages = extract_text_pdf(path)
            elif ext == ".docx":
                pages = extract_text_docx(path)
            elif ext == ".txt":
                pages = extract_text_txt(path)
            else:
                print(f"  Skipping unsupported file type: {filename}")
                continue
            for text, page_num in pages:
                if text.strip():
                    results.append({"source": filename, "page": page_num, "text": text})
            print(f"  Loaded: {filename} ({len(pages)} page(s))")
        except Exception as e:
            print(f"  Failed to load {filename}: {e}")
    return results


# ---------- Step 3: chunking ----------

def chunk_text(text: str, chunk_words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_words
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_words - overlap
    return chunks


# ---------- Step 4: embedding + ChromaDB storage ----------

def embed(text: str) -> list[float]:
    resp = requests.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL, "prompt": text})
    resp.raise_for_status()
    return resp.json()["embedding"]


def build_index(docs_dir: str, db_dir: str):
    os.makedirs(docs_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=db_dir)

    # Fresh collection each run for simplicity - swap to get_or_create for incremental indexing
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    print("\nLoading documents...")
    docs = load_documents(docs_dir)
    if not docs:
        print(f"\nNo documents found in '{docs_dir}/'. Add PDFs, .docx, or .txt files and re-run.")
        return None

    print("\nChunking + embedding...")
    idx = 0
    for doc in docs:
        chunks = chunk_text(doc["text"])
        for chunk in chunks:
            if not chunk.strip():
                continue
            vec = embed(chunk)
            collection.add(
                ids=[f"chunk_{idx}"],
                embeddings=[vec],
                documents=[chunk],
                metadatas=[{"source": doc["source"], "page": doc["page"]}],
            )
            idx += 1
    print(f"Indexed {idx} chunks from {len(docs)} document page(s)/section(s).")
    return collection


# ---------- Step 5: retrieval ----------

def retrieve(collection, question: str, top_k: int = TOP_K):
    q_vec = embed(question)
    results = collection.query(query_embeddings=[q_vec], n_results=top_k)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    return list(zip(chunks, metas))


# ---------- Step 6: grounded generation ----------

def generate_answer(question: str, retrieved: list) -> str:
    context_blocks = []

    for i, (chunk, meta) in enumerate(retrieved):
        context_blocks.append(
            f"[SOURCE {i+1}]\n"
            f"Document: {meta['source']}\n"
            f"Page: {meta['page']}\n"
            f"Content:\n{chunk}"
        )

    context = "\n\n".join(context_blocks)

    prompt = f"""
You are a document question-answering assistant.

Your job is to answer the user's question using the provided document excerpts.

IMPORTANT RULES:
1. Carefully inspect ALL provided excerpts before answering.
2. If the answer appears anywhere in the excerpts, you MUST answer using that information.
3. Do not say that information is missing if it is present in any excerpt.
4. Do not use outside knowledge.
5. Do not invent or infer facts that are not present.
6. Prefer the source that directly contains the requested information.
7. If multiple sources contain relevant information, combine them only when appropriate.
8. At the end, identify the source number(s) used.
9. Give a direct, concise answer.

DOCUMENT EXCERPTS:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    resp = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": GEN_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise, grounded document QA assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.1
            }
        },
        timeout=180,
    )

    resp.raise_for_status()
    return resp.json()["message"]["content"]


# ---------- Step 7: interactive test loop ----------

def main():
    print("=" * 60)
    print("PHASE 3 - LOCAL RAG")
    print("=" * 60)

    collection = build_index(DOCS_DIR, DB_DIR)
    if collection is None:
        return

    print("\n" + "=" * 60)
    print("Ready. Ask a question about your documents (or 'exit' to quit).")
    print("=" * 60)

    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        retrieved = retrieve(collection, question)
        print(f"\nRetrieved {len(retrieved)} chunk(s):")
        for i, (chunk, meta) in enumerate(retrieved):
            preview = chunk[:500].replace("\n", " ")
            print(f"  [{i+1}] {meta['source']} (page {meta['page']}): {preview}...")

        print("\nGenerating grounded answer...")
        answer = generate_answer(question, retrieved)
        print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()
