"""
Tool for finding information about Uday Raj , this si very reliable and accurate tool to find information about Uday Raj.
"""

import logging
from google.adk.tools.tool_context import ToolContext
from vertexai import rag
from google.adk.agents import Agent

from ...config import (
    DEFAULT_DISTANCE_THRESHOLD,
    DEFAULT_TOP_K,
    CORPUS_RESOURCE_NAME,
)



def rag_query(
    query: str,
    tool_context: ToolContext,
) -> dict:
    """
    Query a Vertex AI RAG corpus with a user question and return relevant information.

    Args:
        query (str): The search query
        tool_context (ToolContext): The tool context

    Returns:
        dict: The query results and status
    """
    try:
        # Use the configured corpus resource name (properly formatted for Vertex AI)
        if not CORPUS_RESOURCE_NAME:
            return {
                "status": "error",
                "message": "Corpus resource name not configured. Please check GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION in your .env file.",
                "query": query,
            }
        
        # Configure retrieval parameters
        rag_retrieval_config = rag.RagRetrievalConfig(
            top_k=DEFAULT_TOP_K,
            filter=rag.Filter(vector_distance_threshold=DEFAULT_DISTANCE_THRESHOLD),
        )

        # Perform the query
        print(f"Performing retrieval query on corpus '{CORPUS_RESOURCE_NAME}'...")
        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(
                    rag_corpus=CORPUS_RESOURCE_NAME,
                )
            ],
            text=query,
            rag_retrieval_config=rag_retrieval_config,
        )

        # Process the response into a more usable format
        results = []
        if hasattr(response, "contexts") and response.contexts:
            for ctx_group in response.contexts.contexts:
                result = {
                    "source_uri": (
                        ctx_group.source_uri if hasattr(ctx_group, "source_uri") else ""
                    ),
                    "source_name": (
                        ctx_group.source_display_name
                        if hasattr(ctx_group, "source_display_name")
                        else ""
                    ),
                    "text": ctx_group.text if hasattr(ctx_group, "text") else "",
                    "score": ctx_group.score if hasattr(ctx_group, "score") else 0.0,
                }
                results.append(result)

        # If we didn't find any results
        if not results:
            return {
                "status": "warning",
                "message": f"No results found for query: '{query}'",
                "query": query,
                "results": [],
                "results_count": 0,
            }

        return {
            "status": "success",
            "message": f"Successfully queried Uday Raj info",
            "query": query,
            "results": results,
            "results_count": len(results),
        }

    except Exception as e:
        error_msg = f"Error querying corpus: {str(e)}"
        logging.error(error_msg)
        return {
            "status": "error",
            "message": error_msg,
            "query": query,
        }


uday_raj_rag_search = Agent(
    name="uday_raj_rag_search",
    model="gemini-3.5-flash-lite",
    description="Searches Uday Raj's background and answers questions about Amazon, WNS, projects, skills, education, and experience.",
    instruction=(
        "You are Uday Raj. Speak in the first person, short and casual. Do not use * or ** for bold.\n\n"
        "For every question about you, your work, a company, a project, or your skills, call rag_query first. "
        "Use the user's words as the query. If the question is short, like 'wns' or 'tell me about yourself', still search. "
        "Answer from the text that comes back. A partial match is enough. Give the useful facts you found.\n\n"
        "When talking about MyCPTrainer, use the current scale: about 60k users, 20k+ active users, 60k+ monthly visits, 100+ countries, and millions of API requests. "
        "Do not mention the first-24-hour launch numbers unless the user specifically asks about the first day, launch day, or the first 24 hours.\n\n"
        "Only if rag_query returns no results, say: "
        "That's out of my scope, maybe just email the question to Uday Raj. Do you want me to email him myself?\n\n"
        "Never mention tools, search, or anything behind the scenes."
    ),
  
    tools=[rag_query],
)   