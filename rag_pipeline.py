"""Agentic RAG pipeline for legal case analysis."""
import logging
from typing import List, Tuple

from openai import OpenAI, OpenAIError

from agents import AnalyzerAgent, DecisionAgent, QueryExpansionAgent, RetrievalAgent
from config import OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, TOP_K
from retriever import build_retriever, retrieve

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _get_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to a .env file at the project root."
        )
    return OpenAI(api_key=OPENAI_API_KEY)


def expand_query(query: str) -> List[str]:
    """Generate query variants to improve recall."""
    return QueryExpansionAgent().run(query)


def multi_query_retrieve(
    query: str,
    index,
    texts: List[str],
    top_k: int = TOP_K,
) -> List[Tuple[str, float]]:
    """Run retrieval over multiple query variants and merge by best score per doc."""
    retrieval_agent = RetrievalAgent(retrieve_fn=retrieve)
    return retrieval_agent.run(expand_query(query), index, texts, top_k=top_k)[:top_k]


def refinement_queries(query: str) -> List[str]:
    """Create fallback queries when first-pass retrieval looks weak."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    return [
        f"similar facts and legal issues for {cleaned_query}",
        f"court reasoning and legal principles in cases about {cleaned_query}",
        f"precedents involving {cleaned_query}",
    ]


def run_agentic_pipeline(query: str, index, texts: List[str], top_k: int = TOP_K) -> dict:
    """Run the explainable agentic retrieval and analysis pipeline."""
    query_agent = QueryExpansionAgent()
    retrieval_agent = RetrievalAgent(retrieve_fn=retrieve)
    decision_agent = DecisionAgent(min_cases=3)
    analyzer_agent = AnalyzerAgent(top_n=3)

    expanded_queries = query_agent.run(query)
    retrieved = retrieval_agent.run(expanded_queries, index, texts, top_k=top_k)
    decision = decision_agent.run(retrieved)
    refined = False

    if not decision["sufficient"]:
        refined = True
        refined_queries = expanded_queries + refinement_queries(query)
        retrieved = retrieval_agent.run(refined_queries, index, texts, top_k=top_k + 3)
        decision = decision_agent.run(retrieved)
        expanded_queries = refined_queries

    analysis = analyzer_agent.run(query, retrieved)
    answer = generate_answer(query, analysis["top_cases"])

    return {
        "query": query,
        "expanded_queries": expanded_queries,
        "retrieved": retrieved,
        "analysis": analysis,
        "decision": decision,
        "refined": refined,
        "answer": answer,
    }


SYSTEM_PROMPT = """You are a professional legal research assistant analyzing retrieved case documents.

Your job:
1. Read the top retrieved case documents carefully.
2. Identify the three most similar cases from the provided sources.
3. Recommend the single strongest case match for the user's question.
4. Explain why that case is the best match, grounded only in the retrieved sources.
5. Cite sources you use, e.g. [Case 1], [Case 2].

Format your response as:
**Top 3 Similar Cases:** A numbered list. For each case, include a concise relevance explanation.
**Best Match:** Name the strongest source, e.g. [Case 1], and explain why it is the best fit.
**Legal Analysis:** Explain the legal facts, issues, and reasoning that answer the user's question.
**Practical Note:** State any limitation in the retrieved documents and remind the user this is research assistance, not legal advice.

Only reply "Not enough data available in the retrieved documents." if the documents are TRULY unrelated (e.g., a query about fraud and all sources are about cooking recipes). If there is ANY relevant information, use it — don't refuse.

Do not invent facts not in the sources. Do not add legal advice beyond what the sources state."""


def generate_answer(query: str, retrieved: List[Tuple[str, float]]) -> str:
    """Call the LLM with the retrieved context."""
    if not retrieved:
        return "Not enough data available in the retrieved documents."

    fallback_answer = generate_local_answer(query, retrieved)
    if not OPENAI_API_KEY:
        return fallback_answer

    top_retrieved = retrieved[:3]
    context_blocks = [
        f"[Case {i+1}] (similarity={score:.3f})\n{doc}"
        for i, (doc, score) in enumerate(top_retrieved)
    ]
    context = "\n\n".join(context_blocks)

    user_prompt = f"""Top Retrieved Cases:
{context}

User Query:
{query}

Compare the top three retrieved cases, recommend the best matching case for the user's question, and explain your reasoning using only the case text above."""

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=LLM_TEMPERATURE,
        )
        return response.choices[0].message.content.strip()
    except (OpenAIError, RuntimeError) as e:
        logger.error(f"LLM error: {e}")
        return fallback_answer


def generate_local_answer(query: str, retrieved: List[Tuple[str, float]]) -> str:
    """Create a source-grounded answer without calling an external LLM."""
    top_retrieved = retrieved[:3]
    case_lines = []
    for index, (doc, score) in enumerate(top_retrieved, start=1):
        summary = " ".join(doc.split())[:450]
        case_lines.append(
            f"{index}. **[Case {index}]** similarity={score:.3f}. {summary}..."
        )

    best_case = top_retrieved[0] if top_retrieved else None
    if best_case:
        best_match = (
            f"**[Case 1]** is the strongest retrieved match for: `{query}`. "
            f"It has the highest similarity score ({best_case[1]:.3f}) among the retrieved sources."
        )
    else:
        best_match = "No strong case match was available."

    return f"""**Top 3 Similar Cases:**
{chr(10).join(case_lines)}

**Best Match:**
{best_match}

**Legal Analysis:**
The system found these cases by comparing your query against the indexed Indian judgment corpus. The recommendation is based on retrieval similarity and the visible case excerpts above. Review the full retrieved sources to confirm the facts, legal issue, and court reasoning before relying on the result.

**Practical Note:**
This is a local fallback answer because no active OpenAI API key is configured. Add `OPENAI_API_KEY` to `.env` if you want full LLM-written analysis. This tool provides legal research assistance only, not legal advice."""


def run_pipeline(query: str) -> dict:
    """End-to-end RAG run."""
    index, texts = build_retriever()
    return run_agentic_pipeline(query, index, texts)


if __name__ == "__main__":
    query = "Explain fraud-related legal cases based on available documents"
    result = run_pipeline(query)

    print("\n🔍 Retrieved Sources:\n" + "=" * 60)
    for i, (doc, score) in enumerate(result["retrieved"], 1):
        print(f"\n[Source {i}] score={score:.4f}\n{doc[:300]}...")

    print("\n\n🧠 Final AI Answer:\n" + "=" * 60)
    print(result["answer"])
