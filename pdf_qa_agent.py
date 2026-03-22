"""
Challenge B — AI Agent for PDF Summarization and Question Answering
Uses: OpenAI GPT + FAISS vector store + PyPDF2 for text extraction
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path

import faiss
import PyPDF2
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Config ────────────────────────────────────────────────────────────────────
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 100       # overlap between chunks
TOP_K = 4                 # number of chunks to retrieve
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
INDEX_CACHE = ".faiss_index.pkl"


# ── Step 1: PDF Text Extraction ───────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n[Page {page_num + 1}]\n{page_text}"
    return text.strip()


# ── Step 2: Chunking ──────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks for better retrieval."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ── Step 3: Embeddings ────────────────────────────────────────────────────────
def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings using OpenAI's embedding model."""
    response = client.embeddings.create(
        input=texts,
        model=EMBED_MODEL
    )
    return [item.embedding for item in response.data]


# ── Step 4: FAISS Vector Store ────────────────────────────────────────────────
def build_vector_store(chunks: list[str]) -> tuple:
    """Build a FAISS index from text chunks."""
    print(f"📦 Generating embeddings for {len(chunks)} chunks...")
    embeddings = get_embeddings(chunks)

    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    vectors = np.array(embeddings, dtype="float32")
    index.add(vectors)

    return index, embeddings


def retrieve_relevant_chunks(query: str, index, chunks: list[str], embeddings: list, top_k: int = TOP_K) -> list[str]:
    """Find the most relevant chunks for a user query."""
    query_embedding = get_embeddings([query])[0]
    query_vector = np.array([query_embedding], dtype="float32")

    distances, indices = index.search(query_vector, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]


# ── Step 5: LLM Answer Generation ────────────────────────────────────────────
def generate_answer(question: str, context_chunks: list[str]) -> str:
    """Generate a grounded answer from relevant document chunks."""
    context = "\n\n---\n\n".join(context_chunks)

    system_prompt = """You are an expert document analyst. 
Answer questions based ONLY on the provided document context.
If the answer is not in the context, say so clearly.
Be accurate, concise, and helpful."""

    user_prompt = f"""Document Context:
{context}

Question: {question}

Provide a clear, accurate answer based on the document context above."""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        max_tokens=800
    )
    return response.choices[0].message.content


def summarize_document(chunks: list[str]) -> str:
    """Generate a high-level summary of the entire document."""
    # Use first ~3000 chars for summary (representative sample)
    sample_text = " ".join(chunks[:6])[:3000]

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You are a document summarization expert. Provide clear, structured summaries."},
            {"role": "user", "content": f"Summarize this document concisely in 3-5 sentences:\n\n{sample_text}"}
        ],
        temperature=0.3,
        max_tokens=400
    )
    return response.choices[0].message.content


# ── Main Agent ────────────────────────────────────────────────────────────────
def run_pdf_agent(pdf_path: str):
    """Main entry point: load PDF, build index, answer questions."""
    if not Path(pdf_path).exists():
        print(f"❌ File not found: {pdf_path}")
        sys.exit(1)

    print(f"\n📄 Loading PDF: {pdf_path}")

    # Extract text
    raw_text = extract_text_from_pdf(pdf_path)
    if not raw_text:
        print("❌ Could not extract text from PDF.")
        sys.exit(1)
    print(f"✅ Extracted {len(raw_text)} characters")

    # Chunk
    chunks = chunk_text(raw_text)
    print(f"✅ Created {len(chunks)} chunks")

    # Build FAISS index
    index, embeddings = build_vector_store(chunks)
    print("✅ Vector store ready")

    # Auto-generate summary
    print("\n📝 Generating document summary...")
    summary = summarize_document(chunks)
    print("\n" + "=" * 60)
    print("DOCUMENT SUMMARY:")
    print(summary)
    print("=" * 60)

    # Q&A loop
    print("\nYou can now ask questions about this document.")
    print("Type 'summary' to see the summary again, or 'quit' to exit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if question.lower() == "summary":
            print(f"\n{summary}\n")
            continue
        if not question:
            continue

        print("🔍 Retrieving relevant sections...")
        relevant_chunks = retrieve_relevant_chunks(question, index, chunks, embeddings)

        print("🤖 Generating answer...")
        answer = generate_answer(question, relevant_chunks)

        print("\n" + "-" * 60)
        print("ANSWER:")
        print(answer)
        print("-" * 60 + "\n")


if __name__ == "__main__":
    print("=" * 60)
    print("   AI PDF Q&A Agent — Challenge B")
    print("=" * 60)

    if len(sys.argv) < 2:
        print("\nUsage: python pdf_qa_agent.py <path_to_pdf>")
        print("Example: python pdf_qa_agent.py document.pdf")
        sys.exit(1)

    run_pdf_agent(sys.argv[1])
