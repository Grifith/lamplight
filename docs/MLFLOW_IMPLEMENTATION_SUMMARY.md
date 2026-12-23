# MLflow Implementation Summary for Genie Test Project

## Executive Summary

We identified key MLflow best practices that can be implemented in **genie_test** for comprehensive observability of your LangGraph-based Genie conversation system.

## Key Questions Answered

### 1. Can MLflow tracing be enabled for local LangGraph development?
**✅ YES** - You don't need to deploy as an MLflow endpoint to use tracing.

### 2. Can we get MLflow logs for LLM calls through the MLflow endpoint?
**✅ YES** - MLflow's `openai.autolog()` automatically traces LLM endpoint calls locally.

## Documentation Created

### 📄 [MLFLOW_LOCAL_TRACING_GUIDE.md](./MLFLOW_LOCAL_TRACING_GUIDE.md)
**Purpose**: Comprehensive guide for enabling MLflow tracing in local LangGraph development

**Key Topics**:
- MLflow tracing architecture (local vs deployed)
- `@mlflow.trace` decorator patterns
- Span types (LLM, AGENT, CHAIN, TOOL, RETRIEVER)
- Implementation plan with phases
- Best practices from production model serving deployments
- Token usage tracking
- Error handling with traces
- Migration path

### 📄 [MLFLOW_LLM_ENDPOINT_TRACING.md](./MLFLOW_LLM_ENDPOINT_TRACING.md)
**Purpose**: Detailed guide for tracing LLM calls made through Databricks MLflow endpoints

**Key Topics**:
- Two-layer tracing architecture (client + server)
- `mlflow.openai.autolog()` integration
- Automatic capture of request/response/tokens
- MLflow UI navigation
- Cost optimization via trace analysis
- Server-side trace correlation

## Best Practices

### 1. **Telemetry Architecture** (Port-Based)
```
telemetry_port.py (Interface)
    ↓
telemetry_adapter.py (Implementation)
    ↓
Structured JSON logging + MLflow metrics
```

**Benefits**: 
- Separation of concerns
- Easy testing with mocks
- Consistent logging patterns

### 2. **@mlflow.trace Decorators**
```python
@mlflow_trace(name="classify", span_type="LLM")
def classify_node(state, classifier, telemetry):
    result = classifier.classify(query)
    telemetry.timing("classify.latency_ms", latency)
    return result
```

**Benefits**:
- Automatic span creation
- Input/output capture
- Nested span hierarchy
- Integration with MLflow UI

### 3. **Token Usage Tracking**
```python
token_usage = state.setdefault("token_usage", [])
token_usage.append({
    "node": "reasoning",
    "input_tokens": response.usage.prompt_tokens,
    "output_tokens": response.usage.completion_tokens,
    "total_tokens": response.usage.total_tokens,
})
```

**Benefits**:
- Cost tracking
- Performance optimization
- Quota management

### 4. **Latency Metrics**
```python
start_time = time.time()
result = agent.execute(query)
latency_ms = (time.time() - start_time) * 1000

telemetry.timing("execute.latency_ms", latency_ms)
telemetry.info("agent_executed", latency_ms=latency_ms)
```

**Benefits**:
- Performance monitoring
- Bottleneck identification
- SLA tracking

### 5. **Audit Logging**
```python
telemetry.audit(
    action="agent_execution",
    actor=user_id,
    resource=f"agent:{agent_name}",
    outcome="success",
    trace_id=trace_id,
    metadata={"intent": intent}
)
```

**Benefits**:
- Compliance
- Debugging
- Security monitoring

### 6. **Version-Safe Decorators**
```python
if hasattr(mlflow, 'trace'):
    mlflow_trace = mlflow.trace
else:
    def mlflow_trace(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
```

**Benefits**:
- Backward compatibility
- Graceful degradation
- No breaking changes

## Implementation Roadmap

### Phase 1: Foundation (1-2 days)
- [ ] Add `mlflow>=3.1.3` to requirements.txt
- [ ] Create `telemetry_adapter.py` (based on DivaTelemetry)
- [ ] Add `_setup_mlflow_tracing()` method to `GenieGraphExecutor.__init__`
- [ ] Add version-safe `mlflow_trace` decorator

### Phase 2: Instrumentation (2-3 days)
- [ ] Add `@mlflow_trace` to all 7 LangGraph nodes:
  - `input_processing` (span_type="CHAIN")
  - `context_retrieval` (span_type="RETRIEVER")
  - `reasoning` (span_type="LLM")
  - `memory_store` (span_type="CHAIN")
  - `genie_execution` (span_type="AGENT")
  - `response_formatting` (span_type="CHAIN")
  - `memory_persistence` (span_type="CHAIN")
- [ ] Wrap `execute_conversation()` in `mlflow.start_run()`
- [ ] Wrap `execute_key_insights_task()` in `mlflow.start_run()`

### Phase 3: Enhancement (2-3 days)
- [ ] Add token usage tracking per node
- [ ] Add latency metrics with `telemetry.timing()`
- [ ] Add audit logging for key events
- [ ] Log artifacts (outputs, SQL queries)
- [ ] Add custom metrics (success rate, error rate)

### Phase 4: Optimization (1-2 days)
- [ ] Analyze traces in MLflow UI
- [ ] Identify bottlenecks
- [ ] Optimize slow nodes
- [ ] Add dashboards/notebooks for trace analysis

## Code Changes Required

### 1. Update requirements.txt
```bash
mlflow>=3.1.3,<4
```

### 2. Create telemetry_adapter.py
```python
# See telemetry_port.py (already created)
# Implement GenieTelemetry based on DivaTelemetry pattern
```

### 3. Update genie_graph.py
```python
# Add to imports
import mlflow

# Add version-safe decorator
if hasattr(mlflow, 'trace'):
    mlflow_trace = mlflow.trace
else:
    def mlflow_trace(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

# Update __init__
def __init__(self, persist_memory=True):
    self._setup_mlflow_tracing()  # NEW - call first
    # ... rest of init

# Add method
def _setup_mlflow_tracing(self):
    """Initialize MLflow for local development."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "genie-graph-dev")
    mlflow.set_experiment(experiment_name)
    
    # Enable autolog
    if hasattr(mlflow, 'openai'):
        mlflow.openai.autolog(log_traces=True, disable=False)
    if hasattr(mlflow, 'langchain'):
        mlflow.langchain.autolog(log_traces=True, disable=False)

# Add decorator to nodes
@mlflow_trace(name="genie_execution", span_type="AGENT")
def _node_genie_execution(self, state):
    # existing code
    pass

@mlflow_trace(name="llm_enrichment", span_type="LLM")
def _call_llm_for_key_insights(self, user_message, genie_response, processed_topics):
    # existing code
    pass

# Wrap execution
def execute_conversation(self, conversation_id, user_message):
    with mlflow.start_run(run_name=f"conv-{conversation_id[:8]}"):
        mlflow.log_param("conversation_id", conversation_id)
        mlflow.log_param("message_length", len(user_message))
        
        result = self.graph.invoke(state)
        
        mlflow.log_metric("success", 1.0)
        return result
```

### 4. Update .env
```bash
# Add MLflow configuration
MLFLOW_TRACKING_URI=mlruns
MLFLOW_EXPERIMENT_NAME=genie-graph-local-dev
```

## What You'll Get

### Before MLflow
```
Logs scattered in files
Manual timing calculations
No token visibility
Hard to debug
No cost tracking
```

### After MLflow
```
✓ Interactive trace UI
✓ Automatic latency tracking
✓ Full token breakdown
✓ Nested span hierarchy
✓ Cost optimization insights
✓ Shareable traces
✓ Historical analysis
```

## Usage Example

```bash
# 1. Install MLflow
pip install mlflow>=3.1.3

# 2. Run your app
streamlit run streamlit_app_langgraph.py

# 3. Open MLflow UI (separate terminal)
mlflow ui --port 5000

# 4. Navigate to http://localhost:5000
# 5. View experiment "genie-graph-local-dev"
# 6. Click on runs to see traces
```

## MLflow UI Structure

```
Experiments
└── genie-graph-local-dev
    ├── Run: conv-abc12345-20260509_143022
    │   ├── Parameters
    │   │   ├── conversation_id: abc12345...
    │   │   ├── user_message: "What are the top insights?"
    │   │   └── llm_model: my-llm-endpoint
    │   │
    │   ├── Metrics
    │   │   ├── success: 1.0
    │   │   ├── total_duration_ms: 8234.56
    │   │   ├── genie_execution.latency_ms: 5678.90
    │   │   └── llm_enrichment.latency_ms: 2345.67
    │   │
    │   ├── Tags
    │   │   ├── task_type: key_insights
    │   │   └── genie_space_id: 01ef...
    │   │
    │   ├── Artifacts
    │   │   └── output_abc12345.json
    │   │
    │   └── Traces
    │       ├── input_processing (span - 45ms)
    │       ├── context_retrieval (span - 120ms)
    │       ├── reasoning (span - 234ms)
    │       ├── memory_store (span - 78ms)
    │       ├── genie_execution (span - 5678ms)
    │       │   └── HTTP POST to Genie API
    │       ├── response_formatting (span - 56ms)
    │       │   └── llm_enrichment (span - 2345ms)
    │       │       ├── Input: {messages, model, temp}
    │       │       ├── Output: {enriched_response}
    │       │       └── Tokens: {prompt: 1250, completion: 850}
    │       └── memory_persistence (span - 123ms)
```

## Key Differences: Local vs Deployed

| Aspect | Local (genie_test) | Deployed (model serving) |
|--------|-------------------|---------------------------|
| **Wrapper** | Standalone LangGraph | `ResponsesAgent` (MLflow model) |
| **Setup** | Manual `mlflow.set_experiment()` | Automatic via `MLFLOW_EXPERIMENT_ID` |
| **Tracing** | `@mlflow.trace` + autolog | Same + auto-context |
| **Storage** | Local `mlruns/` or remote | Databricks workspace |
| **Run Context** | Explicit `mlflow.start_run()` | Automatic per request |
| **Use Case** | Development/debugging | Production serving |
| **Flexibility** | High (iterate fast) | Lower (deploy cycle) |

## Advantages of Local Tracing

1. **Fast Iteration**: No deployment needed
2. **Rich Debugging**: Full trace visibility
3. **Cost Analysis**: Track token usage locally
4. **Performance Tuning**: Identify bottlenecks before deploy
5. **Same Infrastructure**: Production-ready tracing from day 1

## Next Steps

1. **Review**: Read both documentation files
2. **Decide**: Local storage (`mlruns/`) or remote (Databricks)?
3. **Install**: Add MLflow to dependencies
4. **Implement**: Follow Phase 1 of roadmap
5. **Test**: Run a query and view in MLflow UI
6. **Iterate**: Add more instrumentation based on insights

## Questions to Consider

1. **Storage Strategy**: Where should traces be stored?
   - Local: Easy, no network dependency, limited sharing
   - Remote: Team access, persistent, requires credentials

2. **Experiment Organization**: One experiment or multiple?
   - Single: `genie-graph-local-dev` (simpler)
   - Multiple: `genie-conversations`, `genie-key-insights` (better organization)

3. **Trace Retention**: How long to keep traces?
   - Default: Forever (can grow large)
   - Recommended: Cleanup after 30 days

4. **Team Collaboration**: Who needs access?
   - If team needs access → use remote tracking (Databricks)
   - If solo development → local is fine

5. **CI/CD Integration**: Should tests generate traces?
   - Pros: Debug test failures, performance regression detection
   - Cons: More storage, slower tests

## Additional Resources

- **MLflow Docs**: https://mlflow.org/docs/latest/
- **Tracing Guide**: https://mlflow.org/docs/latest/llms/tracing/
- **OpenAI Integration**: https://mlflow.org/docs/latest/llms/openai/
- **LangChain Integration**: https://mlflow.org/docs/latest/llms/langchain/

## Files Created

1. ✅ `telemetry_port.py` - Abstract interface for telemetry
2. ✅ `docs/MLFLOW_LOCAL_TRACING_GUIDE.md` - Comprehensive local tracing guide
3. ✅ `docs/MLFLOW_LLM_ENDPOINT_TRACING.md` - LLM endpoint tracing guide
4. ✅ `docs/MLFLOW_IMPLEMENTATION_SUMMARY.md` - This file

## Implementation Estimate

- **Minimal (basic tracing)**: 4-6 hours
- **Standard (all nodes + metrics)**: 1-2 days
- **Complete (full instrumentation + optimization)**: 3-5 days

## Success Metrics

After implementation, you should be able to:

✅ View all conversation executions in MLflow UI
✅ See nested trace hierarchy for each node
✅ Track token usage per LLM call
✅ Identify bottlenecks (slowest nodes)
✅ Debug errors with full context
✅ Analyze cost patterns
✅ Compare different prompt strategies
✅ Share traces with team (if using remote tracking)

## Conclusion

Production-grade MLflow tracing patterns can be fully adopted for local development in **genie_test**. The key insight is that **local tracing is not only possible but recommended** for iterative development before deploying as an MLflow endpoint.

By implementing these patterns, you'll gain:
- **Observability**: See exactly what's happening in your LangGraph
- **Performance**: Identify and optimize bottlenecks
- **Cost Management**: Track and reduce token usage
- **Debugging**: Rich context for troubleshooting
- **Production Readiness**: Same infrastructure as deployed systems

The implementation is **non-breaking** and can be **incrementally adopted** (add tracing to one node at a time).