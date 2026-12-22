"""StudyPilot Autonomous Agent built with LangChain.

Explicitly implements and logs the 7-stage AIM414 agent lifecycle:
  1. GOAL_INTAKE
  2. REASON / PLAN
  3. TOOL_SELECT
  4. ACT
  5. OBSERVE
  6. MEMORY_UPDATE
  7. TERMINATE
"""
from __future__ import annotations

import json
import time
from typing import Callable, Dict, List, Optional, Tuple

from studypilot.config import (
    GOOGLE_MODEL,
    LLM_PROVIDER,
    MAX_AGENT_STEPS,
    MAX_RETRIES,
    OLLAMA_MODEL,
    OPENAI_MODEL,
    load_prompt,
)
from studypilot.schemas import LifecycleEvent
from studypilot.tools import build_langchain_tools


def create_chat_model():
    """Instantiate the configured LangChain chat model using environment variables."""
    if LLM_PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=GOOGLE_MODEL, temperature=0.2)
    if LLM_PROVIDER == "ollama":
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(model=OLLAMA_MODEL, temperature=0.2)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=OPENAI_MODEL, temperature=0.2)


class StudyPilotAgent:
    """Autonomous tool-calling agent with short-term memory, max-8-step guard, and error handling."""

    def __init__(
        self,
        use_mcp: bool = False,
        max_steps: int = MAX_AGENT_STEPS,
        confirm_callback: Optional[Callable[[str], bool]] = None,
        verbose: bool = True,
    ) -> None:
        self.max_steps = max_steps
        self.verbose = verbose
        self.system_prompt = (
            load_prompt("system_prompt.txt") + "\n\n" + load_prompt("study_plan_prompt.txt")
        )
        mcp_tools = None
        if use_mcp:
            from studypilot.mcp_client import build_mcp_langchain_tools
            mcp_tools = build_mcp_langchain_tools()

        self.tools = build_langchain_tools(
            confirm_callback=confirm_callback,
            mcp_tools=mcp_tools,
        )
        self.tool_map = {t.name: t for t in self.tools}
        self.llm = create_chat_model().bind_tools(self.tools)

        # Short-term conversation memory (retains recent turns across the session)
        from langchain_core.messages import BaseMessage
        self.memory: List[BaseMessage] = []
        self.lifecycle_log: List[LifecycleEvent] = []

    def _log(self, step: int, stage: str, detail: str) -> None:
        event = LifecycleEvent(step=step, stage=stage, detail=detail)
        self.lifecycle_log.append(event)
        if self.verbose:
            print(f"[Step {step} | {stage}] {detail}")

    def _invoke_llm_with_retry(self, messages: list):
        last_error: Optional[Exception] = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                return self.llm.invoke(messages)
            except Exception as exc:
                last_error = exc
                self._log(0, "ERROR", f"Model call failed (attempt {attempt}/{MAX_RETRIES}): {exc}")
                time.sleep(0.5 * attempt)
        raise RuntimeError(f"LLM failed after {MAX_RETRIES} retries: {last_error}")

    def run(self, user_goal: str) -> Tuple[str, List[LifecycleEvent]]:
        """Execute the autonomous perception-reasoning-action loop for a user goal."""
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        self.lifecycle_log = []
        cleaned_goal = (user_goal or "").strip()
        if not cleaned_goal:
            self._log(0, "ERROR", "Empty goal received.")
            return "Please provide a clear study goal (for example, 'Help me prepare for the Embedded Systems quiz in 3 days').", self.lifecycle_log

        # 1. GOAL_INTAKE
        self._log(0, "GOAL_INTAKE", f"Received goal: {cleaned_goal}")
        self.memory.append(HumanMessage(content=cleaned_goal))

        # Keep short-term memory bounded to last 16 messages
        recent = list(self.memory[-16:])
        while recent and not isinstance(recent[0], HumanMessage):
            recent.pop(0)
        working_messages = [SystemMessage(content=self.system_prompt)] + recent

        for step in range(1, self.max_steps + 1):
            # 2. REASON / PLAN
            self._log(step, "REASON/PLAN", "Evaluating goal, memory, and available tools.")
            try:
                ai_msg = self._invoke_llm_with_retry(working_messages)
            except RuntimeError as exc:
                self._log(step, "TERMINATE", f"Graceful abort due to model error: {exc}")
                return f"I could not reach the language model right now ({exc}). Please check your API key or network and try again.", self.lifecycle_log

            working_messages.append(ai_msg)
            self.memory.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                # 6. MEMORY_UPDATE & 7. TERMINATE
                self._log(step, "MEMORY_UPDATE", f"Short-term memory now holds {len(self.memory)} messages.")
                self._log(step, "TERMINATE", "Goal satisfied; returning final grounded response.")
                content = ai_msg.content
                if isinstance(content, list):
                    content = "\n".join(
                        p["text"] if isinstance(p, dict) and "text" in p else str(p)
                        for p in content
                    )
                return str(content), self.lifecycle_log

            # 3. TOOL_SELECT -> 4. ACT -> 5. OBSERVE
            for tc in tool_calls:
                tool_name = tc.get("name", "")
                tool_args = tc.get("args", {})
                tool_id = tc.get("id", f"call_{step}")
                self._log(step, "TOOL_SELECT", f"Selected '{tool_name}' with args={json.dumps(tool_args, ensure_ascii=False)}")

                tool_obj = self.tool_map.get(tool_name)
                if tool_obj is None:
                    obs = f"Tool error: unknown tool '{tool_name}'. Available tools: {list(self.tool_map.keys())}"
                else:
                    self._log(step, "ACT", f"Invoking '{tool_name}'")
                    try:
                        obs = str(tool_obj.invoke(tool_args))
                    except Exception as exc:
                        obs = f"Tool input/execution error in '{tool_name}': {exc}. Please correct inputs or explain the issue."

                preview = obs[:180].replace("\n", " ")
                self._log(step, "OBSERVE", f"Output from '{tool_name}': {preview}{'...' if len(obs) > 180 else ''}")
                t_msg = ToolMessage(content=obs, tool_call_id=tool_id, name=tool_name)
                working_messages.append(t_msg)
                self.memory.append(t_msg)

            self._log(step, "MEMORY_UPDATE", f"Updated short-term state ({len(self.memory)} messages).")

        self._log(self.max_steps, "TERMINATE", f"Reached maximum iteration limit ({self.max_steps} steps).")
        return (
            "I reached the maximum reasoning limit of 8 steps before finalizing. "
            "Please narrow your request or break it into smaller questions."
        ), self.lifecycle_log
