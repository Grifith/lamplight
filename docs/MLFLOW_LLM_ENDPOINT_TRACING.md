# MLflow Tracing for LLM Calls via MLflow Endpoints (Local Development)

## Answer: Yes, you can get MLflow logs for LLM calls made through MLflow endpoints locally!

## Current Setup in Your Code

Looking at `genie_graph.py` lines 930-979, you're making LLM calls like this:

```python
# Line 930-934: OpenAI client pointing to Databricks MLflow endpoint
self.llm_client = OpenAI(
    api_key=self.api_token,
    base_url=f"{self.workspace_url}/serving-endpoints"
)

# Line 947-965: Chat completion call
completion = self.llm_client.chat.completions.create(
    messages=[...],
    model=self.llm_model_name,  # Your MLflow endpoint name
    max_tokens=1800,
    temperature=0.2,
)
```

## How MLflow Tracing Works with Endpoint Calls

### Architecture

```
Your Local App (genie_graph.py)
    │
    ├─ OpenAI Client (base_url = Databricks serving-endpoints)
    │      │
    │      └─ HTTP POST to: {workspace_url}/serving-endpoints/{model_name}/invocations
    │             │
    │             ▼
    │      Databricks Model Serving Endpoint
    │      (MLflow model with autolog enabled)
    │             │
    │             └─ Creates trace on server side
    │                    │
    │                    └─ Stored in Databricks MLflow Tracking Server
    │
    └─ Your Local MLflow Tracing (via @mlflow.trace decorators)
           │
           └─ Creates traces on client side
                  │
                  └─ Stored locally (mlruns/) or remote tracking URI
```

### Two Layers of Tracing

#### **Layer 1: Server-Side Tracing (Automatic)**
- Happens on the Databricks MLflow endpoint
- Captures LLM invocations automatically
- Stored in Databricks MLflow experiment
- **You already get this for free!**

#### **Layer 2: Client-Side Tracing (Manual - What we'll add)**
- Happens in your local Python code
- Captures the full request/response lifecycle
- Links to server-side traces via trace IDs
- Stored locally or in your own experiment

## Implementation: Getting Both Layers

### Step 1: Enable MLflow OpenAI Integration

MLflow has built-in integration for OpenAI-compatible clients that automatically traces calls:

```python
# genie_graph.py - Add to __init__

import mlflow

class GenieGraphExecutor:
    def __init__(self, persist_memory: bool = True):
        """Initialize with MLflow tracing."""
        # Setup MLflow first
        self._setup_mlflow_tracing()
        
        # ... rest of init
        
    def _setup_mlflow_tracing(self):
        """Initialize MLflow tracing for local development."""
        # 1. Set tracking URI
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        
        # 2. Set experiment
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "genie-graph-local-dev")
        mlflow.set_experiment(experiment_name)
        
        # 3. Enable OpenAI autolog (KEY FEATURE!)
        # This automatically traces all OpenAI client calls
        if hasattr(mlflow, 'openai'):
            try:
                mlflow.openai.autolog(
                    log_input_examples=True,
                    log_model_signatures=True,
                    log_models=False,  # Don't log model artifacts
                    log_traces=True,   # Enable trace logging
                    registered_model_name=None,
                    disable=False,
                )
                logger.info("✓ MLflow OpenAI autolog enabled")
            except Exception as e:
                logger.warning(f"MLflow OpenAI autolog failed: {e}")
        
        # 4. Enable LangGraph autolog (for LangGraph nodes)
        if hasattr(mlflow, 'langchain'):
            try:
                mlflow.langchain.autolog(log_traces=True, disable=False)
                logger.info("✓ MLflow LangChain autolog enabled")
            except Exception as e:
                logger.warning(f"MLflow LangChain autolog failed: {e}")
```

### Step 2: Wrap LLM Calls in MLflow Context

```python
# genie_graph.py - Update _call_llm_for_key_insights

@mlflow_trace(name="llm_enrichment", span_type="LLM")
def _call_llm_for_key_insights(
    self,
    user_message: str,
    genie_response: Dict[str, Any],
    processed_topics: List[Dict[str, Any]]
) -> str:
    """Call LLM with automatic MLflow tracing."""
    
    if self.llm_client is None:
        self.llm_client = OpenAI(
            api_key=self.api_token,
            base_url=f"{self.workspace_url}/serving-endpoints"
        )

    # Build prompt (existing code)
    raw_text_blocks = []
    for attachment in genie_response.get("attachments", []):
        if isinstance(attachment, dict) and "text" in attachment:
            raw_text_blocks.append(attachment["text"].get("content", ""))

    prompt = self._build_key_insights_llm_prompt(
        user_message=user_message,
        raw_text="\n\n".join(block for block in raw_text_blocks if block),
        processed_topics=processed_topics
    )

    # MLflow will automatically trace this call with mlflow.openai.autolog()
    start_time = time.time()
    
    completion = self.llm_client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert NPS insight post-processor. "
                    "You enrich and refine topic summaries from Genie results without inventing new facts. "
                    "Always return valid JSON only."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        model=self.llm_model_name,
        max_tokens=1800,
        temperature=0.2,
    )
    
    latency_ms = (time.time() - start_time) * 1000
    response_content = completion.choices[0].message.content or "{}"

    # Log to query_logger (existing)
    self.query_logger.log_llm_call(
        model=self.llm_model_name,
        prompt=prompt,
        response=response_content,
        purpose="key_insights_enrichment",
        metadata={
            "max_tokens": 1800,
            "temperature": 0.2,
            "user_message": user_message,
            "latency_ms": round(latency_ms, 2),
            # NEW: Add token usage from response
            "token_usage": {
                "prompt_tokens": completion.usage.prompt_tokens if completion.usage else None,
                "completion_tokens": completion.usage.completion_tokens if completion.usage else None,
                "total_tokens": completion.usage.total_tokens if completion.usage else None,
            }
        }
    )

    return response_content
```

### Step 3: Add Version-Safe Decorator

```python
# Add at top of genie_graph.py after imports

import mlflow

# MLflow 2.8.0+ compatibility - trace decorator optional
if hasattr(mlflow, 'trace'):
    mlflow_trace = mlflow.trace
else:
    # No-op decorator for older MLflow versions
    def mlflow_trace(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
```

### Step 4: Wrap Key Insights Node

```python
@mlflow_trace(name="key_insights_postprocess", span_type="CHAIN")
def _node_key_insights_postprocess(self, state: KeyInsightsState) -> KeyInsightsState:
    """Node 2: Post-process with MLflow tracing."""
    # ... existing code with LLM call
    # The @mlflow_trace decorator will capture this entire node
    # The mlflow.openai.autolog() will capture the LLM call inside
    return state
```

## What You'll Get

### Local MLflow UI View

After running your app with tracing enabled:

```bash
# Start MLflow UI
mlflow ui --port 5000

# Navigate to http://localhost:5000
```

You'll see:

```
Experiment: genie-graph-local-dev
├── Run: query-{timestamp}
│   ├── Parameters
│   │   ├── conversation_id: abc123
│   │   ├── user_message: "What are the top NPS insights?"
│   │   └── llm_model: my-llm-endpoint
│   │
│   ├── Metrics
│   │   ├── llm.latency_ms: 2345.67
│   │   ├── llm.prompt_tokens: 1250
│   │   ├── llm.completion_tokens: 850
│   │   └── llm.total_tokens: 2100
│   │
│   └── Traces
│       ├── key_insights_postprocess (span)
│       │   └── llm_enrichment (span - LLM type)
│       │       ├── Input: {messages, model, temperature, max_tokens}
│       │       ├── Output: {response_content}
│       │       ├── Token Usage: {prompt/completion/total}
│       │       └── Latency: 2345ms
│       │
│       └── genie_execution (span - AGENT type)
│           ├── Input: {user_message}
│           ├── Output: {genie_response}
│           └── Latency: 5678ms
```

### Remote Databricks MLflow View

If you configure remote tracking:

```bash
# .env
MLFLOW_TRACKING_URI=databricks
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
DATABRICKS_TOKEN=<your-token>
MLFLOW_EXPERIMENT_NAME=/Users/your.email@company.com/genie-graph-dev
```

Your local traces will be sent to Databricks and appear alongside the server-side endpoint traces!

## Detailed Implementation Example

### Complete Updated genie_graph.py Structure

```python
"""
LangGraph Implementation for Genie with MLflow Tracing
"""

from typing import TypedDict, List, Dict, Any, Optional
import json
import logging
import time
import os
from datetime import datetime
from pathlib import Path

# MLflow imports
import mlflow
from openai import OpenAI

# Version-safe decorator
if hasattr(mlflow, 'trace'):
    mlflow_trace = mlflow.trace
else:
    def mlflow_trace(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

logger = logging.getLogger(__name__)

class GenieGraphExecutor:
    """Manages conversation flow with MLflow tracing."""

    def __init__(self, persist_memory: bool = True):
        """Initialize with MLflow tracing enabled."""
        # IMPORTANT: Setup MLflow BEFORE other components
        self._setup_mlflow_tracing()
        
        # ... rest of initialization
        self.memory = MemorySystem(persist_dir=persist_dir) if persist_memory else None
        self.workspace_url: Optional[str] = None
        self.api_token: Optional[str] = None
        self.space_id: Optional[str] = None
        self.llm_model_name: str = DEFAULT_LLM_MODEL_NAME
        self.llm_client: Optional[Any] = None
        self.graph = self._build_graph()
        self.key_insights_graph = self._build_key_insights_graph()
        self.query_logger = get_query_logger()
        
        logger.info("GenieGraphExecutor initialized with MLflow tracing")

    def _setup_mlflow_tracing(self):
        """Initialize MLflow tracing for local development.
        
        This enables automatic tracing of:
        - OpenAI client calls (via mlflow.openai.autolog)
        - LangGraph nodes (via mlflow.langchain.autolog)
        - Custom spans (via @mlflow.trace decorators)
        """
        # 1. Configure tracking
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        logger.info(f"MLflow tracking URI: {tracking_uri}")
        
        # 2. Set experiment
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "genie-graph-local-dev")
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow experiment: {experiment_name}")
        
        # 3. Enable OpenAI autolog (captures LLM endpoint calls)
        if hasattr(mlflow, 'openai'):
            try:
                mlflow.openai.autolog(
                    log_input_examples=True,
                    log_model_signatures=True,
                    log_models=False,
                    log_traces=True,
                    disable=False,
                )
                logger.info("✓ MLflow OpenAI autolog enabled - LLM calls will be traced")
            except Exception as e:
                logger.warning(f"MLflow OpenAI autolog failed: {e}")
        else:
            logger.warning("mlflow.openai not available - upgrade to mlflow>=2.10")
        
        # 4. Enable LangChain autolog (captures LangGraph nodes)
        if hasattr(mlflow, 'langchain'):
            try:
                mlflow.langchain.autolog(log_traces=True, disable=False)
                logger.info("✓ MLflow LangChain autolog enabled - LangGraph traces will be captured")
            except Exception as e:
                logger.warning(f"MLflow LangChain autolog failed: {e}")
        else:
            logger.warning("mlflow.langchain not available - LangGraph tracing disabled")

    def execute_key_insights_task(self, user_message: str, conversation_id: Optional[str] = None):
        """Execute key insights task with MLflow run tracking."""
        if not self.initialize_config():
            return {"error": "Configuration failed"}

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        conv_id = conversation_id or f"key-insights-{timestamp}"
        
        # Wrap entire execution in MLflow run
        with mlflow.start_run(run_name=f"key-insights-{conv_id[:8]}"):
            # Log input parameters
            mlflow.log_param("conversation_id", conv_id)
            mlflow.log_param("user_message", user_message[:100])
            mlflow.log_param("task_type", "key_insights")
            mlflow.log_param("llm_model", self.llm_model_name)
            mlflow.log_param("genie_space_id", self.space_id)
            
            try:
                # Build state
                state: KeyInsightsState = {
                    "user_message": user_message,
                    "conversation_id": conv_id,
                    "genie_response": None,
                    "topic_candidates": [],
                    "llm_enrichment": None,
                    "key_insights_output": None,
                    "reasoning_steps": [],
                    "error": None,
                    "timestamp": datetime.now().isoformat()
                }

                # Execute graph (all nodes traced automatically)
                start_time = time.time()
                result = self.key_insights_graph.invoke(state)
                total_duration = time.time() - start_time

                # Log metrics
                mlflow.log_metric("success", 1.0 if not result.get("error") else 0.0)
                mlflow.log_metric("total_duration_ms", total_duration * 1000)
                mlflow.log_metric("reasoning_steps", len(result.get("reasoning_steps", [])))
                
                # Log output artifact
                if result.get("key_insights_output"):
                    output_path = f"output_{conv_id}.json"
                    with open(output_path, "w") as f:
                        json.dump(result["key_insights_output"], f, indent=2)
                    mlflow.log_artifact(output_path)
                    os.remove(output_path)  # Cleanup
                
                return result

            except Exception as e:
                logger.error(f"Key insights task failed: {e}")
                mlflow.log_metric("success", 0.0)
                mlflow.log_param("error", str(e))
                mlflow.log_param("error_type", type(e).__name__)
                return {"error": str(e)}

    @mlflow_trace(name="llm_enrichment", span_type="LLM")
    def _call_llm_for_key_insights(
        self,
        user_message: str,
        genie_response: Dict[str, Any],
        processed_topics: List[Dict[str, Any]]
    ) -> str:
        """Call LLM endpoint with automatic tracing.
        
        The @mlflow_trace decorator creates a span for this function.
        The mlflow.openai.autolog() creates a nested span for the actual LLM call.
        """
        if self.llm_client is None:
            self.llm_client = OpenAI(
                api_key=self.api_token,
                base_url=f"{self.workspace_url}/serving-endpoints"
            )

        # Build prompt
        raw_text_blocks = []
        for attachment in genie_response.get("attachments", []):
            if isinstance(attachment, dict) and "text" in attachment:
                raw_text_blocks.append(attachment["text"].get("content", ""))

        prompt = self._build_key_insights_llm_prompt(
            user_message=user_message,
            raw_text="\n\n".join(block for block in raw_text_blocks if block),
            processed_topics=processed_topics
        )

        # Make LLM call (automatically traced by mlflow.openai.autolog)
        start_time = time.time()
        
        completion = self.llm_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert NPS insight post-processor. "
                        "You enrich and refine topic summaries from Genie results without inventing new facts. "
                        "Always return valid JSON only."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model=self.llm_model_name,
            max_tokens=1800,
            temperature=0.2,
        )
        
        latency_ms = (time.time() - start_time) * 1000
        response_content = completion.choices[0].message.content or "{}"

        # Extract token usage
        token_usage = None
        if completion.usage:
            token_usage = {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }

        # Log to existing query_logger
        self.query_logger.log_llm_call(
            model=self.llm_model_name,
            prompt=prompt,
            response=response_content,
            purpose="key_insights_enrichment",
            metadata={
                "max_tokens": 1800,
                "temperature": 0.2,
                "user_message": user_message,
                "latency_ms": round(latency_ms, 2),
                "token_usage": token_usage,
            }
        )

        return response_content

    @mlflow_trace(name="genie_execution", span_type="AGENT")
    def _node_genie_execution(self, state: ConversationState) -> ConversationState:
        """Execute Genie with tracing."""
        # Existing implementation
        # This entire function is now wrapped in an MLflow span
        return state

    @mlflow_trace(name="key_insights_genie_call", span_type="AGENT")
    def _node_key_insights_genie_call(self, state: KeyInsightsState) -> KeyInsightsState:
        """Node 1: Call Genie with tracing."""
        # Existing implementation
        return state

    @mlflow_trace(name="key_insights_postprocess", span_type="CHAIN")
    def _node_key_insights_postprocess(self, state: KeyInsightsState) -> KeyInsightsState:
        """Node 2: Post-process with LLM enrichment (traced)."""
        # Existing implementation that calls _call_llm_for_key_insights
        # Both this span and the LLM call span will be captured
        return state
```

## Environment Configuration

Create or update your `.env`:

```bash
# Databricks Configuration (existing)
DATABRICKS_PROFILE=DEFAULT
GENIE_SPACE_ID=your-space-id
LLM_MODEL_NAME=my-llm-endpoint

# MLflow Configuration (NEW)
MLFLOW_TRACKING_URI=mlruns  # Local storage
# OR for remote tracking:
# MLFLOW_TRACKING_URI=databricks
# DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
# DATABRICKS_TOKEN=your-token

MLFLOW_EXPERIMENT_NAME=genie-graph-local-dev
```

## Installation

Update `requirements.txt`:

```bash
# Add MLflow
mlflow>=3.1.3,<4

# Your existing dependencies
requests>=2.31.0
openai>=1.0.0
python-dotenv>=1.0.0
# ... rest
```

Install:

```bash
pip install -r requirements.txt
```

## Usage Workflow

### 1. Run Your App

```bash
# Run Streamlit app
streamlit run streamlit_app_langgraph.py

# Or CLI
python cli.py --query "What are the top NPS insights?"
```

### 2. View Traces Locally

```bash
# Start MLflow UI
mlflow ui --port 5000

# Open browser
open http://localhost:5000
```

### 3. Navigate Traces

```
Experiments → genie-graph-local-dev → Runs
↓
Click on a run (e.g., "key-insights-abc12345-20260509_143022")
↓
View Tabs:
├── Parameters: conversation_id, user_message, llm_model
├── Metrics: success, total_duration_ms, reasoning_steps
├── Artifacts: output_abc12345.json
└── Traces: Interactive span tree
    ├── key_insights_genie_call (span)
    │   ├── Duration: 5678ms
    │   ├── Input: {user_message}
    │   └── Output: {genie_response}
    │
    ├── key_insights_postprocess (span)
    │   ├── Duration: 2500ms
    │   └── llm_enrichment (nested span - LLM)
    │       ├── Duration: 2345ms
    │       ├── Input: {messages, model, temperature}
    │       ├── Output: {response_content}
    │       └── Token Usage: {prompt: 1250, completion: 850, total: 2100}
    │
    └── key_insights_formatter (span)
        ├── Duration: 123ms
        ├── Input: {llm_enrichment, processed_topics}
        └── Output: {key_insights_output}
```

## What MLflow Captures from LLM Endpoint Calls

### Automatic Capture (via mlflow.openai.autolog)

✅ **Request Details:**
- Model name (endpoint name)
- Messages (system + user prompts)
- Parameters (temperature, max_tokens, etc.)
- Timestamp

✅ **Response Details:**
- Generated text
- Token usage (prompt/completion/total)
- Finish reason
- Model version (if available)

✅ **Performance Metrics:**
- Latency (ms)
- Tokens per second
- Time to first token (if streaming)

✅ **Error Handling:**
- Exception type
- Error message
- Stack trace

### Additional Manual Logging

You can add more context:

```python
@mlflow_trace(name="llm_enrichment", span_type="LLM")
def _call_llm_for_key_insights(self, user_message, genie_response, processed_topics):
    # Log additional context as span attributes
    mlflow.set_tag("task_type", "key_insights_enrichment")
    mlflow.set_tag("genie_response_status", genie_response.get("status"))
    mlflow.set_tag("topic_count", len(processed_topics))
    
    # Make LLM call (auto-traced)
    completion = self.llm_client.chat.completions.create(...)
    
    # Log custom metrics
    if completion.usage:
        mlflow.log_metric("llm.prompt_tokens", completion.usage.prompt_tokens)
        mlflow.log_metric("llm.completion_tokens", completion.usage.completion_tokens)
        mlflow.log_metric("llm.total_cost_estimate", 
                         (completion.usage.prompt_tokens * 0.00001 + 
                          completion.usage.completion_tokens * 0.00003))
    
    return completion.choices[0].message.content
```

## Viewing Server-Side Traces

The LLM endpoint itself (running on Databricks) also logs traces. To view those:

### Option 1: Databricks MLflow UI

1. Navigate to your Databricks workspace
2. Go to **Machine Learning** → **Experiments**
3. Find experiment: `/serving-endpoints/{your-model-name}`
4. View runs created by the serving endpoint

### Option 2: Link Client + Server Traces

To correlate your local traces with server traces, use trace context propagation:

```python
import mlflow
from openai import OpenAI

# Create client with trace context headers
client = OpenAI(
    api_key=self.api_token,
    base_url=f"{self.workspace_url}/serving-endpoints",
    default_headers={
        # Propagate MLflow trace context
        "X-MLflow-Trace-Parent": mlflow.get_trace_context().trace_id
    }
)
```

## Benefits

### 1. End-to-End Visibility
```
Your App → LLM Endpoint → Response
   ↓           ↓            ↓
Local      Server-side   Local
Trace        Trace       Trace
```

### 2. Performance Analysis
- Identify slow LLM calls
- Compare prompt strategies
- Optimize token usage
- Track cost per query

### 3. Debugging
- See exact prompts sent
- Verify endpoint responses
- Catch API errors
- Analyze failure patterns

### 4. Cost Optimization
```python
# After a week of traces
mlflow.search_runs(
    experiment_names=["genie-graph-local-dev"],
    filter_string="metrics.llm.total_tokens > 2000"
)
# → Find queries with high token usage
# → Optimize prompts to reduce costs
```

## Comparison: What You Get

| Without MLflow | With MLflow |
|----------------|-------------|
| Basic logging to files | Interactive span tree in UI |
| Manual timing calculations | Automatic latency tracking |
| No token usage visibility | Full token breakdown per call |
| Grep through logs | Query/filter runs in UI |
| No parent-child relationships | Nested span hierarchy |
| Lost after N days | Persistent trace storage |
| Hard to share with team | Share MLflow UI URL |

## Next Steps

1. **Install MLflow**: `pip install mlflow>=3.1.3`
2. **Add tracing setup**: Update `__init__` in `GenieGraphExecutor`
3. **Add decorators**: Apply `@mlflow_trace` to all nodes
4. **Test locally**: Run a query and check `mlflow ui`
5. **Analyze traces**: Identify bottlenecks
6. **Optimize**: Refine based on trace insights

## Questions?

- **Q: Will this affect performance?**
  - A: Minimal overhead (~5-10ms per span)

- **Q: Do I need to change existing code?**
  - A: No! MLflow.openai.autolog() works with existing OpenAI client calls

- **Q: Can I disable tracing in production?**
  - A: Yes, set `MLFLOW_TRACKING_URI=""` or `mlflow.openai.autolog(disable=True)`

- **Q: How much storage will traces use?**
  - A: ~1-5MB per day for typical usage

- **Q: Can I trace other API calls (Genie)?**
  - A: Yes! Use `@mlflow_trace` decorator on any function

## Summary

**Yes, you can get MLflow logs for LLM calls through MLflow endpoints locally:**

1. ✅ Enable `mlflow.openai.autolog()` in your initialization
2. ✅ Add `@mlflow.trace` decorators to functions
3. ✅ Wrap execution in `mlflow.start_run()` context
4. ✅ View traces in `mlflow ui` (local or remote)
5. ✅ Get automatic capture of:
   - Request/response payloads
   - Token usage
   - Latency metrics
   - Error traces
   - Nested span hierarchy

**The best part**: It works with your existing OpenAI client code with minimal changes!
