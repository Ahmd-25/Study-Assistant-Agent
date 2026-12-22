# StudyPilot — Autonomous Study Assistant Agent (AIM414)

**Course:** AIM414 – Autonomous Intelligent Systems (2026/2027)  
**Team:**
- **أحمد عبد الناصر خيري البري** (`23013451`) — Agent Orchestration, Lifecycle & Evaluation Lead
- **أحمد أيمن حسن جمعه** (`23018511`) — RAG Pipeline, Custom Tools & MCP Lead

---

## Overview
**StudyPilot** is an autonomous LLM-powered study assistant built with **LangChain**, **ChromaDB (RAG)**, and the **Model Context Protocol (MCP)**. Instead of acting as a static chatbot, StudyPilot accepts a student goal (e.g., *"Help me prepare for the Embedded Systems quiz in 3 days"*), autonomously searches university course PDFs, computes needed study time or target grades, builds a structured day-by-day schedule, cites every source document, and asks for explicit human confirmation before saving files.

## Architecture & Key Features
- **Visible 7-Stage Agent Lifecycle:** `GOAL_INTAKE -> REASON/PLAN -> TOOL_SELECT -> ACT -> OBSERVE -> MEMORY_UPDATE -> TERMINATE`
- **Loop Prevention & Short-Term Memory:** Hard cap of `MAX_AGENT_STEPS = 8` with bounded session chat memory.
- **Graceful Error Handling:** Handles empty inputs, Pydantic validation errors, missing RAG hits, and LLM API retries without crashing.
- **4 Core Tools + Safe File Saver:**
  1. `search_course_material` *(custom RAG)* — queries ChromaDB (`chunk_size=800`, `overlap=100`, `top_k=4`) and cites source PDF filenames.
  2. `make_study_plan` *(custom, exposed via MCP)* — builds a validated day-by-day schedule.
  3. `grade_calculator` *(custom, exposed via MCP)* — calculates exact marks & percentage required on remaining exams.
  4. `web_search` *(ready-made LangChain DuckDuckGo tool)* — retrieves supplementary external explanations.
  5. `save_study_plan` *(safety-gated)* — enforces human confirmation (`y/n`) and path sanitization before writing to `outputs/`.
- **MCP Server & Client (Bonus):** `src/studypilot/mcp_server.py` exposes `make_study_plan`, `grade_calculator`, and the `studypilot://courses/catalog` resource over `stdio`.
- **Knowledge Base:** 12 university course PDFs in `knowledge_base/` (Embedded Systems lectures & practice sheets + AIM414 lectures & grading policy).

## Setup Instructions

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (NEVER commit .env!)
cp .env.example .env
# Edit .env and set OPENAI_API_KEY (or GOOGLE_API_KEY / Ollama)

# 4. Build the ChromaDB vector index from knowledge_base/ (12 PDFs)
python scripts/build_index.py
```

## Running StudyPilot

```bash
# Run the interactive agent CLI (local tools)
PYTHONPATH=src python -m studypilot.cli

# Run the interactive agent CLI with MCP Client -> MCP Server (stdio)
PYTHONPATH=src python -m studypilot.cli --use-mcp

# Start the MCP server standalone (for inspection or external MCP clients)
PYTHONPATH=src python -m studypilot.mcp_server
```

## Testing & Evaluation

```bash
# Run unit & integration tests (no API key required)
pytest -v

# Run offline RAG retrieval evaluation on test_questions.json
python evaluation/run_evaluation.py

# Run full 15-question live LLM evaluation
python evaluation/run_evaluation.py --live --use-mcp
```

## Repository Structure

```text
StudyPilot/
├── prompts/                 # Separate readable prompt templates (system_prompt.txt, study_plan_prompt.txt)
├── src/studypilot/          # Core package (agent, rag_pipeline, tools, schemas, mcp_server, mcp_client, cli)
├── knowledge_base/          # 12 university course PDF documents (Embedded Systems & AIM414)
├── scripts/build_index.py   # ChromaDB ingestion script
├── evaluation/              # 15 test questions & evaluation harness
├── tests/                   # Pytest verification suite
├── .env.example             # Environment variable template (no secrets)
├── requirements.txt
└── README.md
```

## AI Assistance Declaration
AI coding assistants were used to help scaffold the LangChain/MCP boilerplate, draft sample course PDFs, and refine documentation. All code, RAG parameters, tool schemas, and evaluation tests were reviewed, tested, and understood by the team.
