"""
Challenge A — AI Web Search Agent
Uses: OpenAI GPT + DuckDuckGo (free, no API key needed)
"""

import os
import json
import requests
from duckduckgo_search import DDGS
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web using DuckDuckGo and return top results."""
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title", ""),
                "snippet": r.get("body", ""),
                "url": r.get("href", "")
            })
    return results


def build_context(search_results: list[dict]) -> str:
    """Format search results into a context string for the LLM."""
    context = ""
    for i, result in enumerate(search_results, 1):
        context += f"[Source {i}] {result['title']}\n"
        context += f"URL: {result['url']}\n"
        context += f"Content: {result['snippet']}\n\n"
    return context


def generate_answer(query: str, context: str) -> str:
    """Use OpenAI to generate a grounded answer from search context."""
    system_prompt = """You are a helpful AI assistant that answers questions based on web search results.
Use ONLY the provided search context to answer. Be concise and accurate.
Always cite which sources you used."""

    user_prompt = f"""User Question: {query}

Search Results Context:
{context}

Please provide:
1. A clear, accurate answer based on the search results
2. List of sources used (title + URL)"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,
        max_tokens=800
    )
    return response.choices[0].message.content


def run_agent(query: str) -> dict:
    """Main agent function: takes a query, searches, and returns answer + sources."""
    print(f"\n🔍 Searching for: {query}")

    # Step 1: Web search
    search_results = web_search(query)
    if not search_results:
        return {"answer": "No results found.", "sources": []}

    print(f"✅ Found {len(search_results)} results")

    # Step 2: Build context
    context = build_context(search_results)

    # Step 3: Generate answer via LLM
    print("🤖 Generating answer...")
    answer = generate_answer(query, context)

    # Step 4: Extract sources
    sources = [r["url"] for r in search_results if r["url"]]

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":
    print("=" * 60)
    print("       AI Web Search Agent — Challenge A")
    print("=" * 60)

    while True:
        query = input("\nEnter your question (or 'quit' to exit): ").strip()
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not query:
            continue

        result = run_agent(query)

        print("\n" + "=" * 60)
        print("ANSWER:")
        print(result["answer"])
        print("\nSOURCES:")
        for src in result["sources"]:
            print(f"  • {src}")
        print("=" * 60)
