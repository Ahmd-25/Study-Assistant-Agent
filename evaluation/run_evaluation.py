"""Run the 15-question StudyPilot evaluation suite (live LLM or offline tool check)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studypilot.rag_pipeline import retrieve_course_material


def run_offline_rag_check(questions: list) -> dict:
    """Verify RAG retrieval hit rate on all knowledge-base questions without an API key."""
    rag_qs = [q for q in questions if q.get("expected_source")]
    passed = 0
    details = []
    for q in rag_qs:
        res = retrieve_course_material(q["question"], k=4)
        sources = [c.source for c in res.results]
        hit = q["expected_source"] in sources
        passed += int(hit)
        details.append(
            {
                "id": q["id"],
                "expected_source": q["expected_source"],
                "retrieved_sources": sources,
                "hit": hit,
            }
        )
    return {
        "mode": "offline_rag_verification",
        "rag_questions_tested": len(rag_qs),
        "rag_source_hits": passed,
        "hit_rate": round(passed / max(1, len(rag_qs)), 3),
        "details": details,
    }


def run_live_agent_eval(questions: list, use_mcp: bool = False) -> dict:
    """Run all 15 questions through the live LangChain StudyPilotAgent."""
    from studypilot.agent import StudyPilotAgent

    agent = StudyPilotAgent(use_mcp=use_mcp, confirm_callback=lambda _: False, verbose=False)
    results = []
    tool_matches = 0
    source_matches = 0
    source_applicable = 0

    for q in questions:
        agent.memory.clear()
        answer, logs = agent.run(q["question"])
        called = [e.detail.split("'")[1] for e in logs if e.stage == "TOOL_SELECT" and "'" in e.detail]
        tool_ok = all(exp in called for exp in q["expected_tools"])
        tool_matches += int(tool_ok)
        src_ok = True
        if q.get("expected_source"):
            source_applicable += 1
            src_ok = q["expected_source"] in answer
            source_matches += int(src_ok)
        results.append(
            {
                "id": q["id"],
                "category": q["category"],
                "expected_tools": q["expected_tools"],
                "called_tools": called,
                "tool_ok": tool_ok,
                "source_ok": src_ok,
                "steps": max((e.step for e in logs), default=0),
                "answer_preview": answer[:220],
            }
        )

    return {
        "mode": "live_agent_evaluation",
        "total_questions": len(questions),
        "tool_choice_accuracy": round(tool_matches / len(questions), 3),
        "source_citation_accuracy": round(source_matches / max(1, source_applicable), 3),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run against live LLM API.")
    parser.add_argument("--use-mcp", action="store_true", help="Use MCP server in live mode.")
    args = parser.parse_args()

    q_path = ROOT / "evaluation/test_questions.json"
    questions = json.loads(q_path.read_text(encoding="utf-8"))

    report = run_live_agent_eval(questions, use_mcp=args.use_mcp) if args.live else run_offline_rag_check(questions)
    out_path = ROOT / "evaluation/eval_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
