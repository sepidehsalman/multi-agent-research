from langgraph.graph import StateGraph, START, END

from app.graph.state import ResearchState
from app.agents.coordinator import coordinator_agent


def create_research_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("coordinator", coordinator_agent)

    builder.add_edge(START, "coordinator")
    builder.add_edge("coordinator", END)

    return builder.compile()


research_graph = create_research_graph()
