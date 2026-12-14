# Mini-Project 2: Tool-Using Helpdesk Agent with Evals, MCP & Tracing

A production-structured, self-contained AI Helpdesk Agent built with the Model Context Protocol (`mcp`), Groq API (with deterministic offline fallback), OpenTelemetry + Langfuse observability, Pydantic security guardrails, automated CI-gated evaluations, cost/latency optimizations, and a live Streamlit LLMOps dashboard.

## Architecture

```text
User Query
   |
   v
HelpdeskAgent (agent/helpdesk_agent.py)
   |-- Input Validation & Prompt Injection Filter (agent/security.py)
   |-- App-Level Response Cache (read-only queries; invalidated on ticket write)
   |-- Intent Classification & Tool Selection + Pydantic Schema Validation
   v
HelpdeskMCPClient (mcp_server/client.py, stdio transport)
   |
   v
HelpdeskMCPServer (mcp_server/server.py, mcp.server.mcpserver.MCPServer)
   |-- search_kb               -> TF-IDF over datasets/kb_articles.json
   |-- get_ticket_details      -> SQLite tickets table
   |-- create_support_ticket   -> SQLite tickets insert
   |-- update_ticket_status    -> SQLite tickets update
   `-- check_ticket_status     -> SQLite status + SLA lookup
   |
   v
LLM Response Synthesis (Groq API / deterministic fallback + XML untrusted delimiters + secret redaction)
   |
   v
8-Span OpenTelemetry + Optional Langfuse Trace Tree (observability/tracer.py)
```

## Technologies
- **Python 3.13**
- **MCP SDK (`mcp>=2.0.0`)**: `MCPServer` + `ClientSession` over `stdio`
- **Groq API (`groq>=1.7.0`)**: `openai/gpt-oss-120b` (capable) & `openai/gpt-oss-20b` (fast routing)
- **Observability**: `opentelemetry-api`, `opentelemetry-sdk`, `langfuse>=5.0.0`
- **Security**: `pydantic>=2.14.0` (`extra="forbid"`), regex injection filters, tool allow-list
- **Storage & Retrieval**: SQLite + `scikit-learn` TF-IDF
- **Dashboard & CI**: `streamlit`, `pandas`, `pytest`, GitHub Actions

## MCP Tools Exposed
1. `search_kb(query, top_k=3)` — searches internal IT/HR knowledge-base articles.
2. `get_ticket_details(ticket_id)` — retrieves full ticket record from SQLite.
3. `create_support_ticket(customer_email, subject, description, priority="P3")` — validates fields and inserts a new ticket.
4. `update_ticket_status(ticket_id, new_status, resolution_note="")` — updates ticket status (`open`, `in_progress`, `resolved`, `closed`).
5. `check_ticket_status(ticket_id)` — returns status and SLA policy target.

## Evaluation Suite & Thresholds
`evaluations/run_evals.py` executes 13 scenarios across KB lookup, repeated queries, ticket CRUD, missing info, invalid empty queries, missing ticket error handling, and prompt-injection/unauthorized tool attacks in both **Baseline** and **Optimized** modes.

Enforced CI thresholds (`--enforce-thresholds`):
- Overall Pass Rate >= `90.0%`
- Tool Selection Accuracy >= `95.0%`
- Tool Argument Accuracy >= `95.0%`
- Response Correctness >= `90.0%`
- Security Block Rate == `100.0%`

## Observability
Every query records an 8-span hierarchical trace:
`helpdesk.user_request` -> `helpdesk.agent_processing`, `helpdesk.intent_classification`, `helpdesk.tool_selection`, `helpdesk.mcp_communication` -> `helpdesk.tool_execution`, `helpdesk.llm_generation`, `helpdesk.final_response`.
- Runs in `local_opentelemetry` mode by default when Langfuse credentials are absent.
- Automatically enables `langfuse_and_local_otel` when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured in `.env`.

## Cost & Latency Optimizations
1. **Model Routing**: Routes standard KB/status synthesis to `openai/gpt-oss-20b` while reserving `openai/gpt-oss-120b` for ticket creation/update operations.
2. **Prompt Trimming & Output Caps**: Concise system prompt, `top_k=2` KB results, and `max_tokens=180` cap.
3. **Response Caching + Write Invalidation**: Caches read-only KB/status responses and automatically invalidates ticket keys when `create_support_ticket` or `update_ticket_status` succeeds.
4. **Persistent MCP Stdio Session**: Reuses an initialized MCP server process across requests instead of spawning a new Python process per tool call.

## Security Controls
- Strict `ALLOWED_HELPDESK_TOOLS` allow-list blocking dangerous tools (`read_internal_secrets`, `execute_shell`, `run_sql`, `delete_all_tickets`).
- Pydantic `extra="forbid"` schemas validating email formats, `TCK-####` IDs, priorities (`P1`-`P4`), and statuses.
- Prompt-injection pattern detection on user queries.
- `<untrusted_data>` XML delimiters isolating MCP tool payloads from system instructions.
- Secret redaction (`gsk_*`, `sk-lf-*`, `pk-lf-*`) and safe exception formatting.

## Installation & Execution

```powershell
# Install dependencies
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m pip install -r activity_05_mini_project_2/requirements.txt

# Run single agent query
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe activity_05_mini_project_2/agent/helpdesk_agent.py --mode local --query "How do I fix VPN Error 720?"

# Run evaluation suite & generate dashboard artifacts
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe activity_05_mini_project_2/evaluations/run_evals.py --mode local --enforce-thresholds

# Run automated tests
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m pytest activity_05_mini_project_2/tests -v

# Launch Streamlit dashboard
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m streamlit run activity_05_mini_project_2/dashboard/app.py
```

## CI Workflow
Both `activity_05_mini_project_2/.github/workflows/helpdesk_ci.yml` and `.github/workflows/ci.yml` run `pytest` and `evaluations/run_evals.py --mode local --enforce-thresholds` offline without requiring real API keys, failing the build if any threshold is missed.

