# Quick Start: Enable MLflow Tracing in 15 Minutes

## Goal
Add MLflow tracing to your genie_test project to get:
- Interactive trace visualization in MLflow UI
- Automatic token usage tracking
- Latency metrics per node
- Full observability of LangGraph execution

## Prerequisites
- Your project already runs successfully
- Python 3.8+ with pip
- 15 minutes

## Step-by-Step

### Step 1: Install MLflow (2 minutes)

```bash
# Add to requirements.txt
echo "mlflow>=3.1.3,<4" >> requirements.txt

# Install
pip install mlflow>=3.1.3
```

**Verify installation:**
```bash
python -c "import mlflow; print(f'MLflow {mlflow.__version__} installed')"
```

### Step 2: Configure Environment (1 minute)

Add to your `.env` file:

```bash
# MLflow Configuration
MLFLOW_TRACKING_URI=mlruns
MLFLOW_EXPERIMENT_NAME=genie-graph-local-dev
```

**What this does:**
- `MLFLOW_TRACKING_URI=mlruns` → Store traces locally in `mlruns/` directory
- `MLFLOW_EXPERIMENT_NAME=...` → Organize traces in named experiment

### Step 3: Add MLflow Setup (5 minutes)

Open `genie_graph.py` and add these changes:

#### 3a. Add imports at top
```python
import mlflow
import os

# Version-safe decorator
if hasattr(mlflow, 'trace'):
    mlflow_trace = mlflow.trace
else:
    def mlflow_trace(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
```

#### 3b. Add setup method to GenieGraphExecutor class
```python
class GenieGraphExecutor:
    def __init__(self, persist_memory: bool = True):
        # ADD THIS LINE FIRST (before other init)
        self._setup_mlflow_tracing()
        
        # ... rest of existing __init__ code

    def _setup_mlflow_tracing(self):
        """Initialize MLflow tracing for local development."""
        try:
            # Set tracking URI
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
            mlflow.set_tracking_uri(tracking_uri)
            
            # Set experiment
            experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "genie-graph-local-dev")
            mlflow.set_experiment(experiment_name)
            
            # Enable OpenAI autolog (traces LLM endpoint calls)
            if hasattr(mlflow, 'openai'):
                mlflow.openai.autolog(log_traces=True, disable=False)
                logger.info("✓ MLflow OpenAI autolog enabled")
            
            # Enable LangChain autolog (traces LangGraph nodes)
            if hasattr(mlflow, 'langchain'):
                mlflow.langchain.autolog(log_traces=True, disable=False)
                logger.info("✓ MLflow LangChain autolog enabled")
                
            logger.info(f"✓ MLflow tracing initialized: {experiment_name}")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")
```

### Step 4: Add Trace Decorators (5 minutes)

Add `@mlflow_trace` decorator to key nodes in `genie_graph.py`:

```python
# Example: Genie execution node
@mlflow_trace(name="genie_execution", span_type="AGENT")
def _node_genie_execution(self, state: ConversationState) -> ConversationState:
    # existing code unchanged
    return state

# Example: LLM enrichment call
@mlflow_trace(name="llm_enrichment", span_type="LLM")
def _call_llm_for_key_insights(self, user_message, genie_response, processed_topics):
    # existing code unchanged
    return response_content
```

**Recommended decorators to add:**

| Function | Decorator | Span Type |
|----------|-----------|-----------|
| `_node_input_processing` | `@mlflow_trace(name="input_processing", span_type="CHAIN")` | CHAIN |
| `_node_context_retrieval` | `@mlflow_trace(name="context_retrieval", span_type="RETRIEVER")` | RETRIEVER |
| `_node_reasoning` | `@mlflow_trace(name="reasoning", span_type="LLM")` | LLM |
| `_node_genie_execution` | `@mlflow_trace(name="genie_execution", span_type="AGENT")` | AGENT |
| `_call_llm_for_key_insights` | `@mlflow_trace(name="llm_enrichment", span_type="LLM")` | LLM |
| `_node_key_insights_postprocess` | `@mlflow_trace(name="key_insights_postprocess", span_type="CHAIN")` | CHAIN |

### Step 5: Wrap Execution in MLflow Run (2 minutes)

Wrap your execution methods:

```python
# In execute_key_insights_task method
def execute_key_insights_task(self, user_message: str, conversation_id: Optional[str] = None):
    if not self.initialize_config():
        return {"error": "Configuration failed"}
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conv_id = conversation_id or f"key-insights-{timestamp}"
    
    # ADD THIS WRAPPER
    with mlflow.start_run(run_name=f"key-insights-{conv_id[:8]}"):
        # Log input
        mlflow.log_param("conversation_id", conv_id)
        mlflow.log_param("user_message", user_message[:100])
        
        # Build state (existing code)
        state: KeyInsightsState = {
            "user_message": user_message,
            "conversation_id": conv_id,
            # ... rest of state
        }
        
        try:
            # Execute graph (existing code)
            result = self.key_insights_graph.invoke(state)
            
            # Log success
            mlflow.log_metric("success", 1.0)
            return result
        except Exception as e:
            # Log failure
            mlflow.log_metric("success", 0.0)
            mlflow.log_param("error", str(e))
            raise
```

### Step 6: Test It! (2 minutes)

#### 6a. Run your app
```bash
# If using Streamlit
streamlit run streamlit_app_langgraph.py

# If using CLI
python cli.py --query "What are the top insights?"
```

#### 6b. Check that traces are being created
```bash
# You should see a new directory
ls -la mlruns/

# Output should show:
# mlruns/
# ├── 0/                    (experiment ID)
# │   ├── meta.yaml
# │   └── <run-id>/         (run directories)
# └── .trash/
```

### Step 7: View Traces in MLflow UI (1 minute)

```bash
# Start MLflow UI (in a new terminal)
mlflow ui --port 5000

# Open browser
open http://localhost:5000
```

**What you'll see:**

```
MLflow UI
├── Experiments (left sidebar)
│   └── genie-graph-local-dev
│
└── Runs Table
    ├── key-insights-abc12345-20260509_143022
    │   ├── Status: FINISHED
    │   ├── Duration: 8.2s
    │   └── Click to view details →
    │
    └── Click a run to see:
        ├── Parameters (conversation_id, user_message)
        ├── Metrics (success: 1.0)
        └── Traces (interactive span tree) ← THE MAGIC!
```

**Click on "Traces" tab to see:**
```
Trace Timeline
├── key_insights_genie_call (5678ms)
├── key_insights_postprocess (2500ms)
│   └── llm_enrichment (2345ms)
│       ├── Input: {messages, model, temperature}
│       ├── Output: {response}
│       └── Token Usage: {prompt: 1250, completion: 850}
└── key_insights_formatter (123ms)
```

## Verification Checklist

✅ MLflow installed (`pip list | grep mlflow`)
✅ `.env` configured with `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME`
✅ `_setup_mlflow_tracing()` added to `__init__`
✅ `@mlflow_trace` decorators added to nodes
✅ Execution wrapped in `mlflow.start_run()`
✅ `mlruns/` directory created after running a query
✅ MLflow UI accessible at http://localhost:5000
✅ Traces visible in UI with span hierarchy

## What You Get Immediately

### 1. Interactive Trace Visualization
- See execution flow through LangGraph
- Identify bottlenecks (which node is slow)
- Understand timing relationships

### 2. Automatic Token Tracking
- Prompt tokens per LLM call
- Completion tokens per LLM call
- Total tokens (for cost estimation)

### 3. Error Context
- Full stack traces
- Input/output at error point
- Timing before failure

### 4. Historical Analysis
- Compare runs side-by-side
- Track performance over time
- Search/filter by parameters

## Common Issues

### Issue: "ModuleNotFoundError: No module named 'mlflow'"
**Solution:**
```bash
pip install mlflow>=3.1.3
```

### Issue: "mlruns/ directory not created"
**Solution:**
- Check that `_setup_mlflow_tracing()` is called in `__init__`
- Verify `.env` has `MLFLOW_TRACKING_URI=mlruns`
- Check logs for MLflow initialization messages

### Issue: "No traces shown in MLflow UI"
**Solution:**
- Ensure `@mlflow_trace` decorators are applied
- Check that `mlflow.start_run()` wrapper is in place
- Verify MLflow autolog is enabled (check logs)

### Issue: "MLflow UI shows no experiments"
**Solution:**
```bash
# Check tracking URI matches
echo $MLFLOW_TRACKING_URI  # Should be "mlruns" or path
mlflow ui --backend-store-uri mlruns --port 5000
```

## Next Steps

### Immediate (Done in Quick Start)
- ✅ Basic tracing enabled
- ✅ View traces in MLflow UI

### Short Term (Next 1-2 days)
- Add `@mlflow_trace` to remaining nodes
- Add latency metrics via telemetry
- Log more metadata (genie_space_id, etc.)

### Medium Term (Next week)
- Create telemetry_adapter.py (already created)
- Add token usage tracking per node
- Add audit logging for key events

### Long Term (Future)
- Remote tracking to Databricks
- Custom dashboards
- Performance benchmarks
- Cost optimization analysis

## Example Output

After running a query, your MLflow UI will show:

```
Run: key-insights-abc12345-20260509_143022

Parameters:
  conversation_id: abc12345-6789...
  user_message: What are the top NPS insights?
  task_type: key_insights

Metrics:
  success: 1.0
  
Traces:
  ┌─ key_insights_genie_call (5678ms)
  │  ├─ Input: {user_message: "What are..."}
  │  └─ Output: {status: "COMPLETED", attachments: [...]}
  │
  ├─ key_insights_postprocess (2500ms)
  │  └─ llm_enrichment (2345ms) [LLM span]
  │     ├─ Model: my-llm-endpoint
  │     ├─ Input Tokens: 1250
  │     ├─ Output Tokens: 850
  │     ├─ Total Tokens: 2100
  │     └─ Latency: 2345ms
  │
  └─ key_insights_formatter (123ms)
     ├─ Input: {llm_enrichment: {...}, topics: [...]}
     └─ Output: {executive_summary: "...", topics: [...]}
```

## Resources

- **Full Guide**: See `MLFLOW_LOCAL_TRACING_GUIDE.md`
- **LLM Endpoint Tracing**: See `MLFLOW_LLM_ENDPOINT_TRACING.md`
- **Implementation Summary**: See `MLFLOW_IMPLEMENTATION_SUMMARY.md`
- **MLflow Docs**: https://mlflow.org/docs/latest/llms/tracing/

## Support

If you encounter issues:
1. Check the logs for MLflow initialization messages
2. Verify environment variables are set correctly
3. Ensure MLflow version is >=3.1.3
4. Review the comprehensive guides in `docs/`

## Celebrate! 🎉

You now have production-grade observability for your LangGraph application!

**Before:**
```
[Running query...]
[Some logs...]
[Done]
```

**After:**
```
[Running query...]
✓ MLflow tracing initialized: genie-graph-local-dev
✓ MLflow OpenAI autolog enabled
✓ MLflow LangChain autolog enabled
[Traces being captured...]
[Done]

View traces: http://localhost:5000
```

Time to explore your traces and optimize your LangGraph! 🚀
