"""Pydantic v2 schemas for typed tool inputs, validated outputs, and lifecycle logs."""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class CourseChunk(BaseModel):
    source: str = Field(..., description="Filename of the source PDF document.")
    page: int = Field(..., ge=1, description="1-based page number inside the PDF.")
    content: str = Field(..., description="Cleaned text excerpt from the course material.")


class CourseSearchResult(BaseModel):
    query: str
    found: bool
    results: List[CourseChunk] = Field(default_factory=list)
    message: str


class StudyPlanInput(BaseModel):
    course_name: str = Field(..., min_length=2, description="Course title, e.g., Embedded Systems.")
    topics: List[str] = Field(..., min_length=1, description="List of topics or lectures to study.")
    days: int = Field(..., ge=1, le=30, description="Number of days available before the quiz/exam.")
    hours_per_day: float = Field(..., gt=0, le=16, description="Study hours available per day.")

    @field_validator("topics")
    @classmethod
    def clean_topics(cls, value: List[str]) -> List[str]:
        cleaned = [t.strip() for t in value if t and t.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty study topic is required.")
        return cleaned


class StudyDayBlock(BaseModel):
    day: int
    focus: str
    topics: List[str]
    hours_allocated: float
    recommended_activities: List[str]


class StudyPlanOutput(BaseModel):
    course_name: str
    total_days: int
    hours_per_day: float
    total_hours: float
    schedule: List[StudyDayBlock]
    summary: str


class GradeCalculatorInput(BaseModel):
    current_score: float = Field(..., ge=0, le=100, description="Marks earned so far (out of current_weight).")
    current_weight: float = Field(..., ge=0, le=100, description="Total weight of completed assessments (0-100).")
    remaining_weight: float = Field(..., gt=0, le=100, description="Total weight of remaining assessments (1-100).")
    target_grade: float = Field(..., ge=0, le=100, description="Desired final course grade (0-100).")


class GradeCalculationResult(BaseModel):
    current_score: float
    current_weight: float
    remaining_weight: float
    target_grade: float
    required_marks_remaining: float
    required_percentage_on_remaining: float
    max_possible_grade: float
    achievable: bool
    advice: str


class SavePlanInput(BaseModel):
    filename: str = Field(..., min_length=3, description="Output filename (e.g., embedded_quiz_plan.md).")
    content: str = Field(..., min_length=10, description="Formatted study plan text to write.")
    confirmed: bool = Field(
        default=False,
        description="Must be True only after explicit user confirmation.",
    )


class SavePlanResult(BaseModel):
    saved: bool
    filepath: Optional[str] = None
    message: str


class LifecycleEvent(BaseModel):
    step: int
    stage: str  # GOAL_INTAKE, PLAN, TOOL_SELECT, ACT, OBSERVE, MEMORY_UPDATE, TERMINATE, ERROR
    detail: str
