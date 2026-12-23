# MLflow Local Tracing Guide for LangGraph Development

## Overview

Yes, **MLflow tracing can be enabled for local LangGraph development** without deploying as an MLflow endpoint. This guide explains how to implement best practices for local development.

## Key Concepts

### 1. MLflow Tracing Architecture

MLflow provides two modes of operation:

#### **Production Mode** (Deployed as MLflow Endpoint)
- LangGraph wrapped in `mlflow.pyfunc.ResponsesAgent`
- Automatic tracing via `MLFLOW_EXPERIMENT_ID` environment variable
- Traces sent to Databricks MLflow tracking server
- Used for production model serving

#### **Local Development Mode** (This Project)
- LangGraph runs standalone (not wrapped in ResponsesAgent)
- Manual tracing setup with `mlflow.set_experiment()` and `@mlflow.trace` decorators
- Traces stored locally or sent to remote tracking server
- Flexible for iterative development and debugging

### 2. What MLflow Tracing Provides

```
@mlflow.trace Decorator Benefits:
├── Automatic span creation with timing
├── Input/output logging for each function
├── Nested trace hierarchy (parent-child relationships)
├── Token usage tracking (when available)
├── Error capture and stack traces
└── Integration with MLflow UI for visualization
```

## Implementation Strategy for Genie Test

### Architecture Comparison

**Production Example**:
```python
# model.py - Production wrapper
class DIVAOrchestrator(ResponsesAgent):  # MLflow serving wrapper
    def load_context(self):
        # Don't call mlflow.set_experiment() - uses MLFLOW_EXPERIMENT_ID env var
        mlflow.langchain.autolog(log_traces=True)
        
    def predict(self, context, model_input):
        # Tracing automatic via ResponsesAgent
        return self.graph.invoke(state)
```

**genie_test** (Local Development - Proposed):
```python
# genie_graph.py - Local development
class GenieGraphExecutor:
    def __init__(self):
        # Explicit experiment setup for local dev
        self._setup_mlflow_tracing()
        
    def _setup_mlflow_tracing(self):
        """Initialize MLflow tracing for local development."""
        mlflow.set_experiment("genie-local-dev")
        mlflow.langchain.autolog(log_traces=True, disable=False)
        
    def execute_conversation(self, user_message):
        # Traces captured automatically by decorators
        with mlflow.start_run(run_name=f"query-{timestamp}"):
            return self.graph.invoke(state)
```

### Decorator Patterns

Example decorator pattern:

```python
# 1. Version-safe decorator pattern (COPY THIS!)
import mlflow

if hasattr(mlflow, 'trace'):
    mlflow_trace = mlflow.trace
else:
    # No-op decorator for older MLflow versions
    def mlflow_trace(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

# 2. Apply decorators with span types
@mlflow_trace(name="classify", span_type="LLM")
def classify_node(state, classifier_port, telemetry_port):
    """LLM-based classification with automatic tracing."""
    result = classifier_port.classify(query, context)
    return result

@mlflow_trace(name="execute", span_type="AGENT")
def execute_node(state, agent_registry, telemetry_port):
    """Agent execution with automatic tracing."""
    result = agent.execute(query)
    return result

@mlflow_trace(name="postprocess", span_type="CHAIN")
def postprocess_node(state, postprocessors, telemetry_port):
    """Post-processing chain with automatic tracing."""
    return processed_result
```

**Span Types Available:**
- `LLM` - LLM API calls
- `AGENT` - Agent execution
- `CHAIN` - Processing chains
- `TOOL` - Tool invocations
- `RETRIEVER` - Memory/context retrieval

## Implementation Plan

### Step 1: Add MLflow to Dependencies

```bash
# requirements.txt
mlflow>=3.1.3,<4
```

### Step 2: Create Telemetry Architecture

```
telemetry_port.py          # Abstract interface (already created)
├── TelemetryPort          # ABC with logging/metrics/audit methods

telemetry_adapter.py       # Concrete implementation
└── GenieTelemetry         # JSON logging + MLflow metrics
```

### Step 3: Update GenieGraphExecutor

Key changes needed in `genie_graph.py`:

```python
class GenieGraphExecutor:
    def __init__(self, persist_memory=True):
        # Setup MLflow tracing FIRST
        self._setup_mlflow_tracing()
        self.telemetry = GenieTelemetry()  # NEW
        # ... rest of init
        
    def _setup_mlflow_tracing(self):
        """Initialize MLflow for local development."""
        # Set tracking URI (local or remote)
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        
        # Create or set experiment
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "genie-graph-dev")
        mlflow.set_experiment(experiment_name)
        
        # Enable LangGraph auto-tracing
        if hasattr(mlflow, 'langchain') and hasattr(mlflow.langchain, 'autolog'):
            try:
                mlflow.langchain.autolog(log_traces=True, disable=False)
            except Exception as e:
                logger.warning(f"MLflow autolog failed: {e}")
```

### Step 4: Add @mlflow.trace Decorators to Nodes

```python
# Add to EVERY node function
@mlflow_trace(name="input_processing", span_type="CHAIN")
def _node_input_processing(self, state):
    """Process input with automatic tracing."""
    # Existing logic
    return state

@mlflow_trace(name="reasoning", span_type="LLM")
def _node_reasoning(self, state):
    """Reasoning with LLM tracing."""
    # Existing logic
    return state

@mlflow_trace(name="genie_execution", span_type="AGENT")
def _node_genie_execution(self, state):
    """Genie API execution with tracing."""
    # Existing logic
    return state
```

### Step 5: Wrap Execution in MLflow Runs

```python
def execute_conversation(self, conversation_id, user_message):
    """Execute with MLflow run tracking."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with mlflow.start_run(run_name=f"conv-{conversation_id[:8]}-{timestamp}"):
        # Log input parameters
        mlflow.log_param("conversation_id", conversation_id)
        mlflow.log_param("message_length", len(user_message))
        
        try:
            result = self.graph.invoke(state)
            
            # Log output metrics
            mlflow.log_metric("success", 1.0)
            mlflow.log_metric("total_steps", len(result['reasoning_steps']))
            
            return result
            
        except Exception as e:
            mlflow.log_metric("success", 0.0)
            mlflow.log_param("error", str(e))
            raise
```

## Local Development Workflow

### 1. Environment Setup

```bash
# .env additions
MLFLOW_TRACKING_URI=mlruns  # Local storage
# OR
MLFLOW_TRACKING_URI=databricks  # Remote Databricks
MLFLOW_EXPERIMENT_NAME=genie-graph-dev
```

### 2. Running with Tracing

```bash
# Install MLflow
pip install mlflow>=3.1.3

# Run your app (Streamlit, CLI, etc.)
python streamlit_app_langgraph.py

# View traces in MLflow UI
mlflow ui --port 5000
# Open http://localhost:5000
```

### 3. MLflow UI Navigation

```
MLflow UI Structure:
├── Experiments
│   └── genie-graph-dev
│       ├── Runs (each conversation)
│       │   ├── Parameters (conversation_id, user_message)
│       │   ├── Metrics (latency, token_usage, success)
│       │   └── Traces (nested span hierarchy)
│       │       ├── input_processing (span)
│       │       ├── context_retrieval (span)
│       │       ├── reasoning (span with LLM details)
│       │       ├── genie_execution (span with API timing)
│       │       └── response_formatting (span)
│       └── Artifacts (logs, outputs)
```

## Best Practices

### 1. Telemetry Separation

```python
# DON'T: Mix tracing and metrics
@mlflow_trace(name="execute")
def execute_node(state):
    mlflow.log_metric("timing", duration)  # WRONG - needs active run

# DO: Separate concerns
@mlflow_trace(name="execute", span_type="AGENT")  # Tracing via decorator
def execute_node(state, telemetry_port):
    start = time.time()
    result = agent.execute(query)
    
    # Metrics via telemetry port (logged to stdout/JSON)
    telemetry_port.timing("execute.latency_ms", (time.time() - start) * 1000)
    telemetry_port.increment("execute.success", 1.0)
    
    return result
```

### 2. Token Usage Tracking

```python
@mlflow_trace(name="reasoning", span_type="LLM")
def _node_reasoning(self, state):
    """Track token usage per node."""
    token_usage = state.setdefault("token_usage", [])
    
    # LLM call
    response = llm_client.chat.completions.create(...)
    
    # Track tokens
    if response.usage:
        token_usage.append({
            "node": "reasoning",
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        })
    
    state["token_usage"] = token_usage
    return state
```

### 3. Error Handling with Tracing

```python
@mlflow_trace(name="genie_execution", span_type="AGENT")
def _node_genie_execution(self, state):
    """Errors automatically captured in trace."""
    try:
        result = genie_client.execute_query(...)
        
        self.telemetry.audit(
            action="genie_execution",
            actor=state.get("user_id"),
            resource=f"space:{self.space_id}",
            outcome="success",
            trace_id=state.get("trace_id"),
        )
        
        return {"genie_response": result}
        
    except Exception as e:
        # Error automatically captured by @mlflow.trace
        self.telemetry.error(
            "genie_execution_failed",
            error=str(e),
            error_type=type(e).__name__,
            trace_id=state.get("trace_id"),
        )
        raise  # Re-raise for trace capture
```

### 4. Latency Tracking Pattern

```python
@mlflow_trace(name="classify", span_type="LLM")
def classify_node(state, classifier, telemetry):
    """Pattern: timing metrics alongside traces."""
    start_time = time.time()
    
    result = classifier.classify(query, context)
    
    latency_ms = (time.time() - start_time) * 1000
    
    # Structured logging with metrics
    telemetry.timing("classify.latency_ms", latency_ms)
    telemetry.info(
        "intent_classified",
        user_id=state.get("user_id"),
        intent=result.intent,
        confidence=result.confidence,
        latency_ms=round(latency_ms, 2)
    )
    
    return {"intent": result.intent, "confidence": result.confidence}
```

## Benefits for Genie Test

### 1. Observability
- See exact execution flow through LangGraph nodes
- Identify bottlenecks (which node is slowest)
- Track token usage per conversation
- Debug errors with full context

### 2. Development Velocity
- Compare different prompt versions
- A/B test reasoning strategies
- Analyze memory retrieval effectiveness
- Optimize Genie API usage patterns

### 3. Production Readiness
- Same tracing infrastructure as deployed systems
- Smooth transition from local → deployed endpoint
- Metrics compatible with Databricks monitoring
- Audit trail for compliance

## Migration Path

```
Phase 1: Foundation (Week 1)
├── Add mlflow to requirements.txt
├── Create telemetry_adapter.py
├── Add version-safe mlflow_trace decorator
└── Setup _setup_mlflow_tracing() in __init__

Phase 2: Instrumentation (Week 2)
├── Add @mlflow_trace to all 7 nodes
├── Wrap execute_conversation() in mlflow.start_run()
├── Add token usage tracking
└── Add latency metrics

Phase 3: Enhancement (Week 3)
├── Add audit logging for key events
├── Implement structured telemetry
├── Add MLflow UI dashboards
└── Document trace analysis workflow

Phase 4: Optimization (Week 4)
├── Analyze trace data for bottlenecks
├── Optimize slow nodes
├── Add custom metrics
└── Setup remote tracking (optional)
```

## Remote Tracking (Optional)

To send traces to Databricks MLflow:

```bash
# .env
MLFLOW_TRACKING_URI=databricks
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
DATABRICKS_TOKEN=<your-token>
MLFLOW_EXPERIMENT_NAME=/Users/your-email/genie-graph-dev
```

## Comparison: Local vs Deployed

| Aspect | Local (genie_test) | Deployed (model serving) |
|--------|-------------------|---------------------------|
| **MLflow Setup** | Manual `mlflow.set_experiment()` | Automatic via `MLFLOW_EXPERIMENT_ID` |
| **Wrapper** | Standalone LangGraph | `ResponsesAgent` wrapper |
| **Tracing** | `@mlflow.trace` decorators | Same + auto-tracing |
| **Tracking URI** | Local `mlruns/` or remote | Databricks workspace |
| **Run Context** | Explicit `mlflow.start_run()` | Automatic per request |
| **Use Case** | Development, debugging | Production serving |
| **Flexibility** | High (iterate quickly) | Lower (deployment cycle) |

## Next Steps

1. **Review**: Check if this approach fits your workflow
2. **Install**: Add `mlflow>=3.1.3` to requirements.txt
3. **Implement**: Start with telemetry_adapter.py
4. **Instrument**: Add decorators to nodes
5. **Test**: Run a query and view traces in MLflow UI
6. **Iterate**: Refine based on trace insights

## Questions to Address

Before implementing, consider:

1. **Storage**: Local `mlruns/` or remote Databricks tracking?
2. **Experiment Naming**: One experiment or separate per feature?
3. **Trace Retention**: How long to keep trace data?
4. **Team Access**: Who needs to view traces?
5. **CI/CD**: Should tests generate traces?

## References

- MLflow Tracing Docs: https://mlflow.org/docs/latest/llms/tracing/index.html
- LangChain Integration: https://mlflow.org/docs/latest/llms/langchain/index.html
- Databricks MLflow: https://docs.databricks.com/mlflow/
