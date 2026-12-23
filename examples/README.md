# Examples

Standalone scripts that show individual pieces of the stack. None of them are
used by the app. Run them **from the repository root** as modules so they can
import the project's root modules (`utils`, `genie_graph`, ...):

```bash
python -m examples.llm_test
```

| Script | What it shows |
|---|---|
| `llm_test.py` | Minimal call to a Databricks model serving endpoint through the OpenAI client |
| `simple_polling_example.py` | Start a Genie conversation and poll until the answer is ready |
| `get_message_result_examples.py` | Three ways to fetch a Genie message result |
| `genie_demo.py` | LangGraph executor with memory, end to end |
| `extract_feedback_tags.py` | Tag free-text feedback with an LLM (uses built-in sample data) |
| `generate_reports.py` | Tag feedback and render an HTML/CSV report |
| `conversation_analyzer.py` | Summarise a conversation log file |

All of them read the same configuration as the app (`.env` / `~/.databrickscfg`, see `env.template`).
