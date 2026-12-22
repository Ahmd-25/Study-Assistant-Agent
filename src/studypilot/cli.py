"""Interactive CLI entry point for StudyPilot."""
from __future__ import annotations

import argparse
import sys

from studypilot.agent import StudyPilotAgent


def cli_confirm(prompt_text: str) -> bool:
    try:
        answer = input(f"\n[HUMAN CONFIRMATION] {prompt_text}").strip().lower()
        return answer in {"y", "yes"}
    except EOFError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="StudyPilot - Autonomous Study Assistant Agent")
    parser.add_argument(
        "--use-mcp",
        action="store_true",
        help="Invoke make_study_plan and grade_calculator through the local MCP server (stdio).",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide step-by-step lifecycle trace.")
    args = parser.parse_args()

    print("=" * 64)
    print(" StudyPilot — Autonomous Study Assistant (AIM414)")
    print(f" Mode: {'MCP Client (stdio)' if args.use_mcp else 'Local Tools'} | Max Steps: 8")
    print(" Type 'exit' or 'quit' to end the session.")
    print("=" * 64)

    agent = StudyPilotAgent(
        use_mcp=args.use_mcp,
        confirm_callback=cli_confirm,
        verbose=not args.quiet,
    )

    while True:
        try:
            user_input = input("\nStudent > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            sys.exit(0)

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        answer, _ = agent.run(user_input)
        print(f"\nStudyPilot >\n{answer}\n")


if __name__ == "__main__":
    main()
