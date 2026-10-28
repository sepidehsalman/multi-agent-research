from typing import TypedDict


class ResearchState(TypedDict):
    company_name: str
    research_plan: list[str]
    web_research: list[dict]
    company_analysis: dict
    competitor_analysis: dict
