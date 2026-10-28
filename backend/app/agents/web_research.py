import os
from pathlib import Path

from dotenv import load_dotenv
from tavily import TavilyClient

from app.graph.state import ResearchState

env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)


tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def web_research_agent(state: ResearchState) -> dict:
    company_name = state["company_name"]
    research_plan = state["research_plan"]

    research_results = []

    # Limit searches to 5 tasks for our MVP
    for task in research_plan[:5]:
        query = f"{company_name} {task}"

        response = tavily_client.search(
            query=query,
            search_depth="basic",
            max_results=3,
        )

        sources = []

        for result in response.get("results", []):
            sources.append(
                {
                    "title": result.get("title"),
                    "url": result.get("url"),
                    "content": result.get("content"),
                }
            )

        research_results.append(
            {
                "task": task,
                "sources": sources,
            }
        )

    return {"web_research": research_results}
