"""Custom & ready-made tools for StudyPilot with typed schemas and safety checks."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, List, Optional

from studypilot.config import OUTPUTS_DIR, RETRIEVAL_TOP_K
from studypilot.rag_pipeline import retrieve_course_material
from studypilot.schemas import (
    CourseSearchResult,
    GradeCalculationResult,
    GradeCalculatorInput,
    SavePlanInput,
    SavePlanResult,
    StudyDayBlock,
    StudyPlanInput,
    StudyPlanOutput,
)


def search_course_material_fn(query: str, top_k: int = RETRIEVAL_TOP_K) -> str:
    """Custom Tool 1 (RAG): Search university course PDFs and return cited excerpts."""
    result: CourseSearchResult = retrieve_course_material(query=query, k=top_k)
    if not result.found:
        return f"NO_RESULTS: {result.message}"

    formatted_parts = []
    for idx, chunk in enumerate(result.results, start=1):
        formatted_parts.append(
            f"[{idx}] Source: {chunk.source} (Page {chunk.page})\n{chunk.content}"
        )
    return "\n\n".join(formatted_parts)


def make_study_plan_fn(
    course_name: str,
    topics: List[str],
    days: int,
    hours_per_day: float,
) -> StudyPlanOutput:
    """Custom Tool 2: Build a balanced day-by-day study schedule."""
    validated = StudyPlanInput(
        course_name=course_name,
        topics=topics,
        days=days,
        hours_per_day=hours_per_day,
    )
    total_hours = round(validated.days * validated.hours_per_day, 2)
    schedule: List[StudyDayBlock] = []

    num_topics = len(validated.topics)
    if validated.days == 1:
        schedule.append(
            StudyDayBlock(
                day=1,
                focus="Intensive Review & Practice",
                topics=validated.topics,
                hours_allocated=validated.hours_per_day,
                recommended_activities=[
                    "Review core definitions and lecture summaries (50% of time)",
                    "Solve practice sheet numerical problems (35% of time)",
                    "Timed self-quiz on key formulas (15% of time)",
                ],
            )
        )
    else:
        study_days = validated.days - 1
        per_day = max(1, math.ceil(num_topics / study_days))
        for d in range(1, study_days + 1):
            start_i = (d - 1) * per_day
            day_topics = validated.topics[start_i : start_i + per_day]
            if not day_topics:
                day_topics = [validated.topics[(d - 1) % num_topics]]
            schedule.append(
                StudyDayBlock(
                    day=d,
                    focus="Concept Mastery & Practice Problems",
                    topics=day_topics,
                    hours_allocated=validated.hours_per_day,
                    recommended_activities=[
                        f"Read lecture notes and summarize key points ({round(validated.hours_per_day * 0.5, 1)}h)",
                        f"Work through practice sheet exercises ({round(validated.hours_per_day * 0.35, 1)}h)",
                        f"Write 5 quick recall flashcards ({round(validated.hours_per_day * 0.15, 1)}h)",
                    ],
                )
            )
        schedule.append(
            StudyDayBlock(
                day=validated.days,
                focus="Full Revision, Past Problems & Timed Mock Quiz",
                topics=validated.topics,
                hours_allocated=validated.hours_per_day,
                recommended_activities=[
                    f"Timed mock quiz covering all {num_topics} topics ({round(validated.hours_per_day * 0.45, 1)}h)",
                    f"Fix mistakes and re-check formulas/protocols ({round(validated.hours_per_day * 0.35, 1)}h)",
                    f"Light final recap before rest ({round(validated.hours_per_day * 0.2, 1)}h)",
                ],
            )
        )

    return StudyPlanOutput(
        course_name=validated.course_name,
        total_days=validated.days,
        hours_per_day=validated.hours_per_day,
        total_hours=total_hours,
        schedule=schedule,
        summary=(
            f"Built a {validated.days}-day study plan for {validated.course_name} "
            f"({total_hours} total hours across {num_topics} topics)."
        ),
    )


def grade_calculator_fn(
    current_score: float,
    current_weight: float,
    remaining_weight: float,
    target_grade: float,
) -> GradeCalculationResult:
    """Custom Tool 3: Calculate marks needed on remaining assessments to reach a target grade."""
    validated = GradeCalculatorInput(
        current_score=current_score,
        current_weight=current_weight,
        remaining_weight=remaining_weight,
        target_grade=target_grade,
    )
    if validated.current_score > validated.current_weight:
        raise ValueError(
            f"current_score ({validated.current_score}) cannot exceed current_weight ({validated.current_weight})."
        )
    if validated.current_weight + validated.remaining_weight > 100.01:
        raise ValueError("current_weight + remaining_weight cannot exceed 100.")

    required_marks = round(max(0.0, validated.target_grade - validated.current_score), 2)
    required_pct = round((required_marks / validated.remaining_weight) * 100.0, 2)
    max_possible = round(validated.current_score + validated.remaining_weight, 2)
    achievable = required_marks <= validated.remaining_weight

    if not achievable:
        advice = (
            f"Target {validated.target_grade}% is not mathematically achievable "
            f"(maximum possible final grade is {max_possible}%). Aim for {max_possible}%."
        )
    elif required_pct == 0:
        advice = f"You have already reached your target of {validated.target_grade}%!"
    elif required_pct >= 85:
        advice = (
            f"Challenging but possible: you need {required_marks}/{validated.remaining_weight} "
            f"({required_pct}%) on remaining assessments. Prioritize high-weight topics."
        )
    else:
        advice = (
            f"Well within reach: you need {required_marks}/{validated.remaining_weight} "
            f"({required_pct}%) on remaining assessments."
        )

    return GradeCalculationResult(
        current_score=validated.current_score,
        current_weight=validated.current_weight,
        remaining_weight=validated.remaining_weight,
        target_grade=validated.target_grade,
        required_marks_remaining=required_marks,
        required_percentage_on_remaining=required_pct,
        max_possible_grade=max_possible,
        achievable=achievable,
        advice=advice,
    )


def save_study_plan_fn(
    filename: str,
    content: str,
    confirmed: bool = False,
    confirm_callback: Optional[Callable[[str], bool]] = None,
    outputs_dir: Path = OUTPUTS_DIR,
) -> SavePlanResult:
    """Side-effect tool with mandatory human confirmation and path sanitization."""
    validated = SavePlanInput(filename=filename, content=content, confirmed=confirmed)

    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(validated.filename).name)
    if not safe_name.endswith((".md", ".txt")):
        safe_name += ".md"

    is_approved = validated.confirmed
    if not is_approved and confirm_callback is not None:
        is_approved = bool(
            confirm_callback(f"Confirm saving study plan to outputs/{safe_name}? [y/N]: ")
        )

    if not is_approved:
        return SavePlanResult(
            saved=False,
            filepath=None,
            message=(
                f"CONFIRMATION_REQUIRED: Please ask the user to confirm saving the plan to "
                f"'outputs/{safe_name}' before calling save_study_plan with confirmed=True."
            ),
        )

    outputs_dir.mkdir(parents=True, exist_ok=True)
    target_path = (outputs_dir / safe_name).resolve()
    if outputs_dir.resolve() not in target_path.parents:
        return SavePlanResult(
            saved=False,
            filepath=None,
            message="Security error: invalid output path.",
        )

    target_path.write_text(validated.content, encoding="utf-8")
    return SavePlanResult(
        saved=True,
        filepath=str(target_path),
        message=f"Study plan successfully saved to {target_path.name}.",
    )


def build_langchain_tools(
    confirm_callback: Optional[Callable[[str], bool]] = None,
    mcp_tools: Optional[list] = None,
) -> list:
    """Assemble LangChain StructuredTools (custom RAG + MCP/local tools + web_search + safe saver)."""
    from langchain_core.tools import StructuredTool

    search_tool = StructuredTool.from_function(
        func=search_course_material_fn,
        name="search_course_material",
        description=(
            "Search the local university course knowledge base (lecture PDFs and practice sheets) "
            "using RAG. Always use this tool for course concepts, formulas, quiz topics, and policies. "
            "Returns top-4 excerpts with exact source PDF filenames."
        ),
    )

    def _save_wrapper(filename: str, content: str, confirmed: bool = False) -> str:
        return save_study_plan_fn(
            filename=filename,
            content=content,
            confirmed=confirmed,
            confirm_callback=confirm_callback,
        ).model_dump_json(indent=2)

    save_tool = StructuredTool.from_function(
        func=_save_wrapper,
        name="save_study_plan",
        description=(
            "Save a study plan to a local markdown file in outputs/. "
            "Requires explicit human confirmation first (set confirmed=True ONLY after the user approves)."
        ),
    )

    # Ready-made LangChain web search tool (Tool 4)
    try:
        from langchain_community.tools import DuckDuckGoSearchRun

        ddg = DuckDuckGoSearchRun()

        def _safe_web_search(query: str) -> str:
            if not query or not query.strip():
                return "Error: web_search query cannot be empty."
            try:
                res = ddg.run(query.strip())
                return res if res else "NO_RESULTS: Web search returned no results."
            except Exception as exc:
                return f"Web search temporarily unavailable ({exc}). Rely on course material."

        web_tool = StructuredTool.from_function(
            func=_safe_web_search,
            name="web_search",
            description=(
                "Search the public web for supplementary explanations, tutorials, or external references "
                "not covered in the local course PDFs."
            ),
        )
    except Exception:
        def _fallback_web_search(query: str) -> str:
            return "Web search dependency not installed. Install duckduckgo-search to enable live web search."

        web_tool = StructuredTool.from_function(
            func=_fallback_web_search,
            name="web_search",
            description="Search the public web for supplementary study references.",
        )

    tools = [search_tool, web_tool, save_tool]

    if mcp_tools:
        tools.extend(mcp_tools)
    else:
        def _plan_wrapper(course_name: str, topics: List[str], days: int, hours_per_day: float) -> str:
            return make_study_plan_fn(course_name, topics, days, hours_per_day).model_dump_json(indent=2)

        def _grade_wrapper(
            current_score: float,
            current_weight: float,
            remaining_weight: float,
            target_grade: float,
        ) -> str:
            return grade_calculator_fn(
                current_score, current_weight, remaining_weight, target_grade
            ).model_dump_json(indent=2)

        tools.extend(
            [
                StructuredTool.from_function(
                    func=_plan_wrapper,
                    name="make_study_plan",
                    description=(
                        "Create a structured day-by-day study schedule given course_name, topics list, "
                        "days available (1-30), and hours_per_day (0.5-16)."
                    ),
                ),
                StructuredTool.from_function(
                    func=_grade_wrapper,
                    name="grade_calculator",
                    description=(
                        "Calculate the exact marks and percentage needed on remaining assessments "
                        "to achieve target_grade given current_score, current_weight, and remaining_weight."
                    ),
                ),
            ]
        )

    return tools
