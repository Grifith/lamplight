# Genie Chat — Databricks AI Assistant

Streamlit chat app powered by the Databricks Genie API, a LangGraph reasoning pipeline, ChromaDB session memory, and persistent Previous Sessions.

> **Disclaimer:** This is an independent project and is not affiliated with or endorsed by Databricks. It runs against *your own* Databricks workspace: queries, results and prompts stay in that workspace and in the local `logs/` and `memory_db/` folders.

---

## Stack

| Layer | Technology |
|-------|-----------|
| **UI** | Streamlit |
| **Reasoning** | LangGraph (7-step pipeline) |
| **Genie API** | Databricks Genie Space API |
| **Memory** | ChromaDB + ONNX embeddings |
| **Python** | 3.13.12 |

---

## Prerequisites

- Python 3.13+
- A Databricks workspace with a [Genie space](https://docs.databricks.com/en/genie/index.html) you can query
- A model serving endpoint for the LLM steps (`LLM_MODEL_NAME`)
- Credentials via a `~/.databrickscfg` profile, or `DATABRICKS_HOST` / `DATABRICKS_TOKEN`

## Quick Start

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp env.template .env   # then fill in your values

# 3. Run the app
python main.py                        # launches Streamlit (default)
python main.py --mode cli --message "What is the data distribution?"  # CLI mode

# OR run Streamlit directly
streamlit run streamlit_app_langgraph.py
```

---

## Project Structure

```
.
├── genie_client.py               # Genie API client (single source of truth)
├── genie_graph.py                # LangGraph execution engine
├── memory_system.py              # ChromaDB session management
├── streamlit_app_langgraph.py    # Main Streamlit UI
├── main.py                       # Unified entry point (CLI + Streamlit)
├── utils.py                      # Shared utilities
│
├── docs/
│   ├── QUICK_START.md            # Setup & first run
│   ├── SETUP.md                  # Environment, config, troubleshooting
│   ├── FEATURES.md               # Previous Sessions feature & API
│   ├── ARCHITECTURE.md           # System design & data flow
│   └── DEVELOPMENT.md            # Developer guide & code patterns
│
├── examples/                     # Standalone example scripts
├── tests/                        # Unit tests + manual diagnostics
├── validation/                   # Validation scripts
├── memory_db/                    # Session storage (auto-created)
└── reports/                      # Generated analysis reports
```

---

## Features

- **Previous Sessions** — conversations auto-save and reload from the sidebar after any restart
- **LangGraph Pipeline** — 7-step reasoning with node-by-node execution visibility
- **ChromaDB Memory** — vector embeddings for semantic session retrieval
- **Reasoning Agent Mode** — LLM-driven adaptive query planning with streaming thinking trace
- **Multi-Space Routing** — automatic routing across multiple Genie spaces
- **Real-time Progress Display** — see live execution updates as queries run with visual indicators
- **CLI Mode** — query Genie directly without the UI

---

## UI Features

### Real-time Progress Display

Watch execution unfold in real-time with live progress updates:

```
🧠 Thinking...
  ✓ Executing: Query 1
  📊 Query 1: Dataset A → 45 rows
  💭 Let me fetch additional context
  ✓ Executing: Query 2
  📊 Query 2: Dataset B → 12 rows
  ✨ Synthesizing final answer from 2 queries...
✅ Complete! (6 steps, 2 queries)
```

**Visual Indicators:**
- 💭 **Reflection** — LLM deciding next steps
- ✓ **Query Title** — Query being executed
- 📊 **SQL Execution** — Query completed with row count
- ✨ **Synthesis** — Final answer generation
- ✗ **Error** — Execution issues

### Thinking Steps in Chat History

Every assistant response preserves its execution trace:

```
🧠 View Thinking Steps (6 steps)
  [Expandable section showing:]
  1. ✓ Query 1 executed
     📊 Query 1: [SQL code] (45 rows)
  2. 💭 Let me fetch additional context...
  3. ✓ Query 2 executed
     📊 Query 2: [SQL code] (12 rows)
```

Click any SQL query to view the full query text.

### Daily Summary Sidebar

Track conversation metrics in the left sidebar:
- Total messages (user + assistant)
- Messages per day
- Session activity timeline

### Consistent Behavior Across Modes

All three execution modes show identical progress:
- **Reasoning Agent** (adaptive multi-query planning)
- **LangGraph Key Insights** (3-node pipeline)
- **LangGraph Standard** (7-node pipeline)

---

## Architecture

```
python main.py
       │
       ├─ streamlit mode ──► streamlit_app_langgraph.py
       │                              │
       │                         genie_graph.py ──► genie_client.py
       │                              │
       │                         memory_system.py ──► ChromaDB
       │
       └─ cli mode ────────► genie_client.py (direct)
```

---

## Environment

```bash
cp env.template .env   # fill in GENIE_SPACE_ID, DATABRICKS_TOKEN, etc.
```

Required environment variables:
- `GENIE_SPACE_ID` — Databricks Genie space ID
- `LLM_MODEL_NAME` — MLflow model endpoint (e.g., `my-llm-endpoint`)
- `DATABRICKS_PROFILE` — Databricks profile from ~/.databrickscfg (default: DEFAULT)

See `docs/SETUP.md` for full environment variable reference.

---

## Multi-Space Routing

The system now supports **multiple Genie spaces** with **automatic routing**:

```
User Question → Router Classifier → Best Space Selection → Reasoning Agent
```

### Features
- 🔀 **LLM-based routing** - Automatically selects appropriate Genie space
- 📦 **Space registry** - Manage multiple spaces via configuration
- 🔧 **Dynamic instructions** - Load space-specific rules at runtime
- 🎯 **Keyword fallback** - Reliable routing even if LLM fails
- ⚙️ **Backward compatible** - Works with or without routing

### Quick Start

**List available spaces:**
```bash
python cli.py --list-spaces
```

**Enable routing:**
```bash
python cli.py "your question" --use-router
```

**Add new space:**
Edit `secure/spaces_config.json`:
```json
{
  "spaces": [
    {
      "space_id": "your_space_id",
      "name": "Your Domain",
      "description": "What this space handles",
      "instruction_file": "secure/your_instructions.md",
      "keywords": ["keyword1", "keyword2"],
      "enabled": true
    }
  ]
}
```

### Configuration

Create `secure/spaces_config.json` to register spaces:
```json
{
  "spaces": [
    {
      "space_id": "your_genie_space_id",
      "name": "Your Domain Name",
      "description": "Description of what this space handles",
      "instruction_file": "secure/your_domain_instructions.md",
      "keywords": ["keyword1", "keyword2", "keyword3"],
      "enabled": true
    }
  ]
}
```

Each space requires an instruction file (e.g., `secure/your_domain_instructions.md`) containing:
- Data sources and table definitions
- SQL rules and conventions
- Output structure guidelines

### Routing Options

**CLI:**
```bash
# List spaces
python cli.py --list-spaces

# Auto-route (LLM selects best space)
python cli.py "your question" --use-router

# Force specific space
python cli.py "your question" --space-id space_id_here
```

**Streamlit UI:**
- Enable "Use Reasoning Agent Mode"
- Enable "Enable Automatic Routing" (optional)

**Programmatic:**
```python
from planner import ReasoningAgent

# With routing
agent = ReasoningAgent(
    workspace_url=workspace_url,
    api_token=api_token,
    model_name=model_name,
    use_router=True  # Auto-select space
)

# Without routing (explicit space)
agent = ReasoningAgent(
    workspace_url=workspace_url,
    api_token=api_token,
    space_id="your_space_id",
    model_name=model_name
)
```

---

## Reasoning Agent Mode

The **Reasoning Agent** implements an adaptive LLM-driven query planner that:

1. **Plans** — LLM decomposes high-level questions into sub-queries
2. **Executes** — Genie API processes each sub-query sequentially
3. **Reflects** — LLM decides if additional queries are needed
4. **Synthesizes** — Final answer follows structured output format

### Usage (CLI)

```bash
python cli.py "Give me the summary view for recent period"
```

### Usage (Streamlit UI)

1. Enable "Use Reasoning Agent Mode" toggle in sidebar
2. Enter your question
3. Watch the streaming thinking trace
4. See the final synthesized answer

### Example Output

```
🧠 Thinking…
======================================================================
  ✓ Query 1: Summary data
  ✓ Query 2: Distribution analysis
  ✓ Query 3: Topic breakdown
  ✓ Query 4: Aggregated metrics
  > Let me fetch additional details for completeness
  ✓ Query 5: Detailed breakdown
  ✓ Query 6: Sample records
  ✓ Query 7: Regional analysis

💡 Thinking complete
======================================================================

### Analysis Summary
Comprehensive analysis based on 7 data queries...

[... formatted answer with insights ...]

======================================================================
📊 Queries executed: 7
📦 Total rows: 1,243
======================================================================
```

### Configuration

**Reflection Interval:** How often to check if more queries needed (default: 4)
**Max Queries:** Hard cap on total queries (default: 15)
**Temperature:** LLM temperature for consistency (default: 0.2)

```python
agent = ReasoningAgent(
    workspace_url=workspace_url,
    api_token=api_token,
    space_id=space_id,
    model_name=model_name,
    reflection_interval=4,   # Check every 4 queries
    max_total_queries=15     # Cap at 15 total
)
```

---

## CLI Commands

### Basic Usage
```bash
# Standard query
python cli.py "your question"

# With routing
python cli.py "your question" --use-router

# Force specific space
python cli.py "your question" --space-id space_id

# List available spaces
python cli.py --list-spaces

# Verbose logging
python cli.py "your question" --verbose

# Custom parameters
python cli.py "your question" \
  --reflection-interval 5 \
  --max-queries 20 \
  --use-router
```

### Examples
```bash
# Basic queries
python cli.py "Give me summary view for recent period"
python cli.py "Show breakdown by category"
python cli.py "What are the key insights?"

# With routing
python cli.py "Customer satisfaction trends" --use-router
python cli.py "Revenue by region" --use-router
```

---

## Project Structure (Complete)

```
.
├── planner/                       # Reasoning Agent
│   ├── space_registry.py          # Multi-space configuration
│   ├── router.py                  # LLM routing classifier
│   ├── reasoning_agent.py         # Main orchestrator
│   ├── llm_planner.py            # LLM interaction
│   ├── genie_client.py           # Genie API wrapper
│   ├── prompts.py                # Dynamic prompt builders
│   └── schemas.py                # Pydantic models
│
├── secure/                       # Sensitive configs (gitignored)
│   ├── spaces_config.json        # Space registry
│   └── *_instruction.md          # Domain instructions
│
├── genie_client.py               # Genie API client
├── genie_graph.py                # LangGraph execution engine
├── memory_system.py              # ChromaDB session management
├── streamlit_app_langgraph.py    # Main Streamlit UI
├── cli.py                        # Reasoning Agent CLI 
├── main.py                       # Unified entry point
├── utils.py                      # Shared utilities
│
├── docs/                         # Documentation
├── examples/                     # Standalone example scripts
├── tests/                        # Unit tests + manual diagnostics
├── memory_db/                    # Session storage (auto-created)
└── README.md                     # This file
```

---

## Testing & Validation

Unit tests mock every external call, so they need no workspace and no `.env`:

```bash
pip install -r requirements-dev.txt
pytest -q

# Without pytest (unittest suites only)
python tests/run_all_tests.py

# Feature validation
python validation/validate_previous_sessions.py
```

---

## Logging & Debugging

All execution traces are logged to the `logs/` directory:

```
logs/
├── queries/                    # SQL queries executed by Genie
│   ├── query_<statement_id>.sql
│   └── queries_<session>.log
├── llm_calls/                  # LLM enrichment calls
│   └── llm_<timestamp>.json
├── genie_calls/                # Genie API responses
│   └── genie_<timestamp>.json
├── reasoning/                  # Pipeline reasoning steps
│   └── reasoning_<session>.jsonl
└── execution_<session>.log     # Main execution log
```

**UI Log Viewer:**
- **Sidebar**: View recent queries, LLM calls, and reasoning steps
- **SQL Display**: Each response shows "🗄️ SQL Queries Executed" section
- **Reasoning Mode**: Expandable SQL sections in thinking trace

**Programmatic Access:**
```python
from query_logger import get_query_logger
from log_viewer import get_recent_queries

logger = get_query_logger()
queries = get_recent_queries(limit=10)
```

**Security:** The `logs/` directory is gitignored and contains sensitive data (queries, results, prompts). Never commit logs to version control.

---

Other files in `tests/` (`diagnose_*.py`, `debug_query.py`, `check_query_result.py`, `test_statement_fetch.py`, `test_mlflow_*.py`) are manual diagnostics that talk to a real workspace.

## Documentation

| Doc | Content |
|-----|---------|
| `docs/QUICK_START.md` | First run in 5 minutes |
| `docs/SETUP.md` | Python 3.13, env vars, troubleshooting |
| `docs/FEATURES.md` | Previous Sessions guide + API reference |
| `docs/ARCHITECTURE.md` | System design, DB schema, data flow |
| `docs/DEVELOPMENT.md` | Code patterns, testing, contributing |


