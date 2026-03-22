# Slooze AI Agent — Take Home Challenge

**Role:** Software Engineer AI  
**Challenges:** A (Web Search Agent) + B (PDF Q&A with RAG)  
**Language:** Python 3.10+

---

## Project Structure

```
slooze-ai-agent/
├── agent/
│   ├── challenge_a/
│   │   └── web_search_agent.py
│   └── challenge_b/
│       └── pdf_qa_agent.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup Instructions

### 1. Clone the repo
```bash
git clone <your-repo-url>
cd slooze-ai-agent
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
Create a `.env` file:
```
OPENAI_API_KEY=sk-your-openai-api-key-here
```

---

## How to Run

### Challenge A — Web Search Agent
```bash
cd agent/challenge_a
python web_search_agent.py
```

Example:
```
Enter your question: What are the latest MacBook specs?

ANSWER:
Recent MacBook Pro models feature Apple's M4 family chips...

SOURCES:
  • https://www.apple.com/macbook-pro/
```

---

### Challenge B — PDF Q&A Agent
```bash
cd agent/challenge_b
python pdf_qa_agent.py path/to/document.pdf
```

Example:
```
DOCUMENT SUMMARY:
The document discusses AI-driven automation in enterprise workflows...

Your question: What methodology was used?

ANSWER:
The study used case studies combined with experimental evaluations...
```

---

## Dependencies

| Library | Purpose |
|---|---|
| `openai` | LLM (GPT-4o-mini) + Embeddings |
| `duckduckgo-search` | Free web search, no API key needed |
| `faiss-cpu` | Vector similarity search |
| `PyPDF2` | PDF text extraction |
| `numpy` | Vector operations |
| `python-dotenv` | Environment variable management |

---

## Architecture Overview

### Challenge A — Web Search Agent
```
User Query → DuckDuckGo Search → Context Builder → GPT-4o-mini → Answer + Sources
```

### Challenge B — RAG Pipeline
```
PDF → Text Extraction → Chunking (500 chars, 100 overlap)
    → OpenAI Embeddings → FAISS Index

On Question → Embed Query → FAISS Top-4 Search → GPT-4o-mini → Answer
```

---

## Design Decisions & Trade-offs

**Challenge A:**
- DuckDuckGo: free, no API key needed. Trade-off: rate limits at scale. Easily swappable with Tavily or SerpAPI.
- GPT-4o-mini: cost-efficient. Trade-off: slightly less powerful than GPT-4o.

**Challenge B:**
- FAISS (local): no cloud dependency, runs offline. Trade-off: index not persisted between runs.
- Chunk size 500 + overlap 100: good balance of precision vs context richness.
- Top-K=4: enough context without hitting token limits.

**Possible enhancements:**
- Persist FAISS index to disk
- Add streaming responses
- Multi-PDF support
- FastAPI + Streamlit web UI
