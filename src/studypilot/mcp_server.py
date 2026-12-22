"""StudyPilot MCP Server (Optional Bonus - AIM414 Section 4.3).

Transport: stdio (default MCP transport for local agent-to-server execution)
Exposed Tools:
  1. make_study_plan(course_name, topics, days, hours_per_day) -> JSON StudyPlanOutput
  2. grade_calculator(current_score, current_weight, remaining_weight, target_grade) -> JSON GradeCalculationResult
Exposed Resource:
  - studypilot://courses/catalog -> List of available PDF course materials

How to start standalone:
  python -m studypilot.mcp_server
"""
from __future__ import annotations

import json
from typing import List

from mcp.server.fastmcp import FastMCP

from studypilot.config import KNOWLEDGE_BASE_DIR
from studypilot.tools import grade_calculator_fn, make_study_plan_fn

mcp = FastMCP("StudyPilot-Tools-Server")


@mcp.tool()
def make_study_plan(
    course_name: str,
    topics: List[str],
    days: int,
    hours_per_day: float,
) -> str:
    """Generate a structured day-by-day study schedule for a university course."""
    plan = make_study_plan_fn(
        course_name=course_name,
        topics=topics,
        days=days,
        hours_per_day=hours_per_day,
    )
    return plan.model_dump_json(indent=2)


@mcp.tool()
def grade_calculator(
    current_score: float,
    current_weight: float,
    remaining_weight: float,
    target_grade: float,
) -> str:
    """Calculate exact marks and percentage required on remaining exams to hit a target grade."""
    result = grade_calculator_fn(
        current_score=current_score,
        current_weight=current_weight,
        remaining_weight=remaining_weight,
        target_grade=target_grade,
    )
    return result.model_dump_json(indent=2)


@mcp.resource("studypilot://courses/catalog")
def course_catalog() -> str:
    """Return JSON list of available course PDF documents in the knowledge base."""
    pdfs = sorted(p.name for p in KNOWLEDGE_BASE_DIR.glob("*.pdf"))
    return json.dumps({"document_count": len(pdfs), "documents": pdfs}, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
