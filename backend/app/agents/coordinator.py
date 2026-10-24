import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from app.graph.state import ResearchState

# Load environment variables from backend/.env
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)


class ResearchPlan(BaseModel):
    tasks: list[str] = Field(description="Research tasks for analyzing the company")


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)


def coordinator_agent(state: ResearchState) -> dict:
    company_name = state["company_name"]

    structured_llm = llm.with_structured_output(ResearchPlan)

    result = structured_llm.invoke(f"""
        You are a research coordinator.

        Create a research plan for analyzing {company_name}.

        Include tasks covering:
        - Company overview
        - Products and services
        - Business model
        - Main competitors
        - Market opportunities and risks

        Return a concise list of actionable research tasks.
        """)

    return {"research_plan": result.tasks}
