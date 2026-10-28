from langgraph.graph import StateGraph, START, END

from app.graph.state import ResearchState
from app.agents.coordinator import coordinator_agent
from app.agents.web_research import web_research_agent
from app.agents.company_analysis import company_analysis_agent


def create_research_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("coordinator", coordinator_agent)
    builder.add_node("web_research", web_research_agent)
    builder.add_node("company_analysis", company_analysis_agent)

    builder.add_edge(START, "coordinator")
    builder.add_edge("coordinator", "web_research")
    builder.add_edge("web_research", "company_analysis")
    builder.add_edge("company_analysis", END)

    return builder.compile()


research_graph = create_research_graph()
