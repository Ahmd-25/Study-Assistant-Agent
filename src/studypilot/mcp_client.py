"""MCP Client bridge that connects StudyPilot to mcp_server.py over stdio."""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def _call_mcp_tool_async(tool_name: str, arguments: Dict[str, Any]) -> str:
    src_dir = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["PYTHONPATH"] = src_dir
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "studypilot.mcp_server"],
        env=env,
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            texts = [getattr(c, "text", str(c)) for c in result.content]
            return "\n".join(texts)


def call_mcp_tool(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Synchronously invoke a tool exposed by StudyPilot's MCP server."""
    return asyncio.run(_call_mcp_tool_async(tool_name, arguments))


def build_mcp_langchain_tools() -> list:
    """Wrap MCP server tools as LangChain StructuredTools for runtime agent invocation."""
    from langchain_core.tools import StructuredTool

    def _mcp_make_study_plan(
        course_name: str, topics: List[str], days: int, hours_per_day: float
    ) -> str:
        return call_mcp_tool(
            "make_study_plan",
            {
                "course_name": course_name,
                "topics": topics,
                "days": days,
                "hours_per_day": hours_per_day,
            },
        )

    def _mcp_grade_calculator(
        current_score: float,
        current_weight: float,
        remaining_weight: float,
        target_grade: float,
    ) -> str:
        return call_mcp_tool(
            "grade_calculator",
            {
                "current_score": current_score,
                "current_weight": current_weight,
                "remaining_weight": remaining_weight,
                "target_grade": target_grade,
            },
        )

    return [
        StructuredTool.from_function(
            func=_mcp_make_study_plan,
            name="make_study_plan",
            description=(
                "[MCP Tool] Create a day-by-day study schedule given course_name, "
                "topics list, days (1-30), and hours_per_day."
            ),
        ),
        StructuredTool.from_function(
            func=_mcp_grade_calculator,
            name="grade_calculator",
            description=(
                "[MCP Tool] Calculate marks and percentage needed on remaining assessments "
                "to reach target_grade."
            ),
        ),
    ]
