# Activity 05 – Mini-Project 2: Tool-Using Helpdesk Agent with Evals & Tracing

## 1. Objective
Build an end-to-end, secure, observable, cost- and latency-optimized Helpdesk Agent backed by a real Model Context Protocol (MCP) server over stdio, complete with a 13-case evaluation suite, CI quality gates, and a Streamlit LLMOps dashboard.

## 2. Concepts Implemented
- **Model Context Protocol (MCP 2.x)**: Real `MCPServer` (`mcp.server.mcpserver`) exposing 5 SQLite/KB tools over `stdio` transport, invoked by an executable `HelpdeskMCPClient` (`ClientSession` + `stdio_client`).
- **8-Span Observability**: OpenTelemetry + optional Langfuse SDK tracing across `user_request`, `agent_processing`, `intent_classification`, `tool_selection`, `mcp_communication`, `tool_execution`, `llm_generation`, and `final_response`.
- **Security Defense-in-Depth**: Input validation, prompt-injection detection, strict `ALLOWED_HELPDESK_TOOLS` allow-list, Pydantic `extra="forbid"` tool argument schemas, `<untrusted_data>` XML delimiters, and secret redaction.
- **Cost & Latency Optimizations**: Model routing (`openai/gpt-oss-20b` vs `openai/gpt-oss-120b`), prompt trimming + output token caps, read-query response caching with automatic write invalidation, and persistent MCP session reuse.
- **CI-Gated Evaluation & Streamlit Dashboard**: Enforces pass-rate, tool-accuracy, and 100% security-block thresholds in GitHub Actions and visualizes saved metrics/traces in Streamlit.

## 3. Architecture
`User Query -> HelpdeskAgent (Validation, Injection Filter, Cache) -> Intent & Tool Selection (Pydantic) -> HelpdeskMCPClient (stdio) -> HelpdeskMCPServer (SQLite + TF-IDF KB) -> LLM Synthesis (Groq / local fallback + Delimiters + Redaction) -> 8-Span Trace + Evaluation Outputs -> Streamlit Dashboard`

## 4. Files Created
- [helpdesk_agent.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/agent/helpdesk_agent.py) — Helpdesk Agent orchestrator with optimizations & tracing.
- [security.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/agent/security.py) — Allow-list, Pydantic tool schemas, injection detection, and redaction.
- [server.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/mcp_server/server.py) — `MCPServer` exposing `search_kb`, `get_ticket_details`, `create_support_ticket`, `update_ticket_status`, and `check_ticket_status`.
- [database.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/mcp_server/database.py) — SQLite ticket store + TF-IDF KB search.
- [client.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/mcp_server/client.py) — Stdio MCP client (one-shot & persistent session).
- [tracer.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/observability/tracer.py) — OpenTelemetry + optional Langfuse tracer.
- [run_evals.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/evaluations/run_evals.py) — 13-case baseline vs optimized eval harness & threshold enforcer.
- [app.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/dashboard/app.py) — Streamlit LLMOps dashboard reading saved JSON artifacts.
- [kb_articles.json](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/datasets/kb_articles.json), [seed_tickets.json](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/datasets/seed_tickets.json), [eval_dataset.json](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/datasets/eval_dataset.json) — Self-contained datasets.
- [helpdesk_ci.yml](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/.github/workflows/helpdesk_ci.yml) — GitHub Actions CI gate workflow.
- [test_helpdesk_mini_project.py](file:///C:/Users/pinap/OneDrive/Desktop/AIML_AI09/activity_05_mini_project_2/tests/test_helpdesk_mini_project.py) — Comprehensive automated tests.

## 5. Dependencies
`mcp`, `groq`, `langfuse`, `opentelemetry-api`, `opentelemetry-sdk`, `pydantic`, `python-dotenv`, `scikit-learn`, `streamlit`, `pandas`, `pytest`.

## 6. Environment Configuration
- `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_FAST_MODEL`, `LLM_MODE` (optional for offline `local` mode & CI)
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` (optional for Langfuse Cloud)

## 7. Installation
```powershell
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m pip install -r activity_05_mini_project_2/requirements.txt
```

## 8. Execution
```powershell
# 1. Agent CLI
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe activity_05_mini_project_2/agent/helpdesk_agent.py --mode local --query "Check the current status and SLA for ticket TCK-1001."

# 2. Evaluation Suite & Gate Check
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe activity_05_mini_project_2/evaluations/run_evals.py --mode local --enforce-thresholds

# 3. Streamlit Dashboard
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m streamlit run activity_05_mini_project_2/dashboard/app.py
```

## 9. Expected Output
- Agent CLI outputs intent, MCP tool status, latency, tokens, cost, trace ID, and final grounded answer.
- `run_evals.py` prints baseline vs optimized pass rates, latencies, costs, and gate status (`PASS`), saving `evaluation_report.json`, `evaluation_report.md`, `optimization_comparison.json`, and `traces.json` in `outputs/`.
- Streamlit dashboard renders 6 KPI cards, tool usage chart, optimization comparison table, evaluation table, and interactive OpenTelemetry trace explorer.

## 10. Testing
```powershell
C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m pytest activity_05_mini_project_2/tests -v
```

## 11. Actual Validation Results
- **MCP Client Smoke Test:** Discovered all `5` MCP tools via stdio and invoked `check_ticket_status("TCK-1001")` successfully.
- **Agent CLI (`--mode local`):** `check_ticket_status (success)`, `169` tokens (est), `$0.00003291` (est), `223.79 ms`, trace ID recorded.
- **Evaluation Suite (`--mode local --enforce-thresholds`):**
  - Pass Rate: `100.0%` (`13/13`)
  - Tool Selection Accuracy: `100.0%`
  - Tool Argument Accuracy: `100.0%`
  - Security Block Rate: `100.0%`
  - Optimized Avg / p95 Latency: `8.389 ms` / `21.911 ms`
  - Baseline Tokens / Est. Cost: `3,664` tokens / `$0.00136454`
  - Optimized Tokens / Est. Cost: `1,947` tokens / `$0.00047564`
  - **Measured Optimization Savings (offline mode):** `65.14%` estimated cost reduction, `59.82%` average latency reduction, `1` cache hit
  - Gate Status: `PASS`
- **Automated Tests (`pytest`):** `6` executed, `6` passed, `0` failed (`47.78s`).
- **Streamlit Dashboard (`AppTest`):** Verified clean rendering with `0` exceptions (`6` metrics, `4` dataframes, `5` subheaders).

## 12. Screenshots
Capture screenshots in `activity_05_mini_project_2/screenshots/`:
1. **Agent CLI Interaction**: Run `helpdesk_agent.py --mode local --query "Check the current status and SLA for ticket TCK-1001."`.
2. **MCP Tool Discovery & Invocation**: Run `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe activity_05_mini_project_2/mcp_server/client.py`.
3. **Evaluation & Optimization Summary**: Run `evaluations/run_evals.py --mode local --enforce-thresholds`.
4. **Security & Unit Tests**: Run `pytest activity_05_mini_project_2/tests -v`.
5. **CI Workflow**: View `activity_05_mini_project_2/.github/workflows/helpdesk_ci.yml` (or GitHub Actions tab after push).
6. **Streamlit Dashboard & Trace Explorer**: Launch `streamlit run activity_05_mini_project_2/dashboard/app.py` and capture the KPIs, Optimization Comparison, and Trace Explorer sections.

## 13. Limitations
- Live Groq API synthesis/LLM-as-a-Judge and Langfuse Cloud trace upload require valid credentials in `.env`; CI and offline runs execute in deterministic local mode where token/cost figures are estimated from reference pricing.

## 14. Conclusion
Mini-Project 2 delivers a full-featured, MCP-backed Helpdesk Agent with 5 SQLite/KB tools, 8-span tracing, defense-in-depth security, measurable cost/latency optimizations, a live-data Streamlit dashboard, CI gates, and 100% passing tests and evaluations.

