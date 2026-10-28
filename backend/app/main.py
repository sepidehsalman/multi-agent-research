from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.graph.workflow import research_graph

app = FastAPI(title="Multi-Agent Research API")


class ResearchRequest(BaseModel):
    company_name: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/research")
def research(request: ResearchRequest):
    result = research_graph.invoke(
        {
            "company_name": request.company_name,
            "research_plan": [],
            "web_research": [],
            "company_analysis": {},
            "competitor_analysis": {},
        }
    )

    return result
