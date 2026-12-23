"""
Enhanced Streamlit Chat Interface with LangGraph Memory & Node Visualization
Integrates the memory system and shows real-time execution of the 7-step reasoning pipeline
"""

# LOAD .ENV FILE FIRST - BEFORE ANY IMPORTS THAT USE ENVIRONMENT VARIABLES
import os
from pathlib import Path

env_path = Path(__file__).parent / ".env"
if env_path.exists():
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=env_path, override=True)
    print(f"✅ Loaded .env file from: {env_path}")
    _space = os.getenv("GENIE_SPACE_ID")
    print(f"✅ Space ID from .env: {_space[:8] + '...' if _space else 'NOT SET'}")
else:
    print(f"⚠️ .env file not found at: {env_path}")

# NOW IMPORT REST OF MODULES
import streamlit as st
import requests
import json
import time
import pandas as pd
from typing import Optional, Tuple, Dict, Any
from datetime import datetime
import logging
from utils import read_databricks_config, get_env_variable, get_genie_space_id
from log_viewer import display_logs_sidebar, show_full_log_viewer
from streamlit_helpers import build_daily_summary, get_verbatim_fallback_status
from streamlit_styles import APP_CSS

# Configure logging FIRST (before using logger)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional plotly import for charts
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning("Plotly not available. Install with: pip install plotly")

# Import our LangGraph components
LANGGRAPH_AVAILABLE = False
try:
    from genie_graph import GenieGraphExecutor
    from memory_system import MemorySystem
    LANGGRAPH_AVAILABLE = True
    logger.info("LangGraph components loaded successfully")
except ImportError as e:
    st.warning(f"⚠️ LangGraph components not available: {e}")
    logger.warning(f"LangGraph import error: {e}")
except Exception as e:
    st.warning(f"⚠️ Error loading LangGraph: {e}")
    logger.warning(f"LangGraph error: {e}")


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Databricks Genie Chat with LangGraph",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown(APP_CSS, unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None
    if "workspace_url" not in st.session_state:
        st.session_state.workspace_url = None
    if "api_token" not in st.session_state:
        st.session_state.api_token = None
    if "space_id" not in st.session_state:
        st.session_state.space_id = None
    if "config_loaded" not in st.session_state:
        st.session_state.config_loaded = False
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "executor" not in st.session_state:
        st.session_state.executor = None
    if "use_langgraph" not in st.session_state:
        st.session_state.use_langgraph = True
    if "use_key_insights_task" not in st.session_state:
        st.session_state.use_key_insights_task = True
    # Real-time execution state (LangGraph)
    if "executing" not in st.session_state:
        st.session_state.executing = False
    if "execution_steps" not in st.session_state:
        st.session_state.execution_steps = []
    if "execution_complete" not in st.session_state:
        st.session_state.execution_complete = False
    if "execution_result" not in st.session_state:
        st.session_state.execution_result = None
    if "current_step_index" not in st.session_state:
        st.session_state.current_step_index = 0
    # Reasoning agent execution state
    if "ra_executing" not in st.session_state:
        st.session_state.ra_executing = False
    if "ra_thinking_steps" not in st.session_state:
        st.session_state.ra_thinking_steps = []
    if "ra_final_answer" not in st.session_state:
        st.session_state.ra_final_answer = None
    if "ra_complete" not in st.session_state:
        st.session_state.ra_complete = False
    # Pending execution tracking
    if "pending_execution" not in st.session_state:
        st.session_state.pending_execution = None


initialize_session_state()

# ============================================================================
# LANGGRAPH NODE VISUALIZATION
# ============================================================================

NODE_DEFINITIONS = [
    ("🔵", "INPUT PROCESSING", "Validate message format and constraints"),
    ("🟡", "CONTEXT RETRIEVAL", "Search memory for relevant context"),
    ("🟢", "REASONING & PLANNING", "Develop execution strategy"),
    ("🟣", "MEMORY STORAGE", "Store reasoning and context"),
    ("🔴", "GENIE EXECUTION", "Call Databricks Genie API"),
    ("🟠", "RESPONSE FORMATTING", "Parse and format results"),
    ("🟦", "MEMORY PERSISTENCE", "Store insights to long-term memory"),
]

def display_daily_summary(messages: list) -> None:
    """Display daily summary and totals in the UI."""
    st.subheader("📅 Daily Summary")

    if not messages:
        st.info("No messages yet. Ask a question to see daily summaries.")
        return

    summary_df = build_daily_summary(messages)
    total_messages = len(messages)
    total_user = sum(1 for m in messages if m.get("role") == "user")
    total_assistant = sum(1 for m in messages if m.get("role") == "assistant")
    total_days = summary_df["date"].nunique() if not summary_df.empty else 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Messages", total_messages)
    with col2:
        st.metric("User Messages", total_user)
    with col3:
        st.metric("Assistant Messages", total_assistant)
    with col4:
        st.metric("Days", total_days)

    if not summary_df.empty:
        st.dataframe(summary_df, use_container_width=True)

def display_node(node_num: int, emoji: str, title: str, description: str,
                status: str = "pending", details: Dict[str, Any] = None):
    """Display a single node in the pipeline."""

    status_class = f"node-{status}"
    status_emoji = {
        "pending": "⏳",
        "processing": "⚙️",
        "success": "✅",
        "error": "❌"
    }.get(status, "❓")

    html = f"""
    <div class="{status_class} node-card">
        <strong>{emoji} Step {node_num}: {title}</strong> {status_emoji}<br>
        <small>{description}</small>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)

    if details and status in ["processing", "success"]:
        with st.expander(f"Details for {title}", expanded=(status == "success")):
            for key, value in details.items():
                if isinstance(value, (list, dict)):
                    st.json(value)
                else:
                    st.write(f"**{key}:** {value}")

def display_collapsible_thinking_step(step_num: int, title: str, description: str,
                                       details: dict = None, sql_query: str = None,
                                       is_completed: bool = False, key_suffix: str = ""):
    """Display a single collapsible thinking step like Databricks Genie."""

    step_key = f"step_{step_num}_{key_suffix}"

    # Initialize session state for this step
    if step_key not in st.session_state:
        st.session_state[step_key] = False

    # Status icon
    status_icon = "✓" if is_completed else "○"
    header_class = "completed" if is_completed else ""

    # Create collapsible header
    col1, col2 = st.columns([20, 1])
    with col1:
        if st.button(
            f"{status_icon} {title}",
            key=f"btn_{step_key}",
            use_container_width=True,
            type="secondary" if not is_completed else "primary"
        ):
            st.session_state[step_key] = not st.session_state[step_key]

    # Show expandable content
    if st.session_state[step_key]:
        with st.container():
            if description:
                st.caption(description)

            if details:
                for key, value in details.items():
                    if isinstance(value, (list, dict)):
                        with st.expander(f"📊 {key}"):
                            st.json(value)
                    else:
                        st.write(f"**{key}:** {value}")

            if sql_query:
                with st.expander("📝 Show Code", expanded=False):
                    st.code(sql_query, language="sql")


def display_reasoning_pipeline(reasoning_steps: list):
    """Display the complete reasoning pipeline with collapsible steps."""

    # Display all nodes as collapsible sections
    for i, (emoji, title, description) in enumerate(NODE_DEFINITIONS, 1):
        # Find if this step was executed
        executed_step = None
        for step in reasoning_steps:
            if step.get("name") and title.lower() in step.get("name", "").lower():
                executed_step = step
                break

        is_completed = executed_step and executed_step.get("status") == "SUCCESS"
        details = executed_step.get("details", {}) if executed_step else None

        display_collapsible_thinking_step(
            step_num=i,
            title=f"{emoji} {title}",
            description=description if not is_completed else None,
            details=details,
            is_completed=is_completed,
            key_suffix="pipeline"
        )

def display_memory_stats(executor: Any):
    """Display memory statistics."""
    if not executor or not executor.memory:
        return

    stats = executor.memory.get_memory_stats()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Short-term Items", stats.get("short_term_items", 0))

    with col2:
        st.metric("Long-term Items", stats.get("long_term_items", 0))

    with col3:
        st.metric("Context Items", stats.get("context_items", 0))

    with col4:
        st.metric("Total Stored",
                 stats.get("short_term_items", 0) + stats.get("long_term_items", 0))


def display_key_insights_pipeline(reasoning_steps: list) -> None:
    """Display the 3-node key insights task execution with collapsible steps."""
    ordered_nodes = [
        ("🔴", "Genie Call", "Call Databricks Genie endpoint"),
        ("🟠", "Post Processing", "LLM enriches and filters candidate topics"),
        ("🟢", "Formatter", "Return Key Insights by Topic structure"),
    ]

    for idx, (emoji, name, desc) in enumerate(ordered_nodes, 1):
        step = next((item for item in reasoning_steps if item.get("name") == name), None)
        is_completed = step and step.get("status") == "SUCCESS"
        details = step.get("details") if step else None

        # Extract SQL query if available (for Genie Call step)
        sql_query = None
        if name == "Genie Call" and details:
            sql_query = details.get("query") or details.get("sql_query")

        display_collapsible_thinking_step(
            step_num=idx,
            title=f"{emoji} {name}",
            description=desc if not is_completed else None,
            details=details,
            sql_query=sql_query,
            is_completed=is_completed,
            key_suffix="insights"
        )


def display_key_insights_output(output: Dict[str, Any]) -> str:
    """Render the structured Key Insights by Topic output and return summary text for chat history."""
    st.success("✓ Key Insights by Topic generated")

    meta_cols = st.columns(3)
    with meta_cols[0]:
        st.metric("Topics", len(output.get("topics", [])))
    with meta_cols[1]:
        st.metric("LLM Status", output.get("llm_status", "unknown"))
    with meta_cols[2]:
        st.metric("Model", output.get("model_name", "N/A"))

    st.caption("Overall Perception source: `summary` column first; sentiment synthesis is used only when summary is unavailable.")

    if output.get("executive_summary"):
        st.info(output["executive_summary"])

    final_sections = output.get("final_sections") or {}
    if final_sections:
        st.markdown("### Final Output")
        st.markdown("**Overall Perception**")
        st.markdown(f"- {final_sections.get('overall_perception', 'N/A')}")

        st.markdown("**Key Strengths**")
        strengths = final_sections.get("key_strengths") or []
        for item in strengths or ["No key strengths available"]:
            st.markdown(f"- {item}")

        st.markdown("**Pain Points**")
        pain_points = final_sections.get("pain_points") or []
        for item in pain_points or ["No pain points available"]:
            st.markdown(f"- {item}")

        verbatims = final_sections.get("illustrative_verbatims") or {}
        st.markdown("**Illustrative Verbatims (strengths, pain points)**")
        st.markdown("- Strengths")
        for quote in (verbatims.get("strengths") if isinstance(verbatims, dict) else []) or ["No strength verbatims available"]:
            st.markdown(f"  - {quote}")
        st.markdown("- Pain Points")
        for quote in (verbatims.get("pain_points") if isinstance(verbatims, dict) else []) or ["No pain-point verbatims available"]:
            st.markdown(f"  - {quote}")
        st.divider()

    topics = output.get("topics", [])
    if not topics:
        st.markdown(output.get("markdown", "No qualifying topics found."))
        return output.get("executive_summary") or "No qualifying topics found."

    for topic in topics:
        with st.container(border=True):
            st.markdown(f"### {topic.get('topic_name', 'Uncategorized')}")

            st.caption(f"{topic.get('response_count', 0)} responses")

            perception = topic.get("overall_perception", {})
            dominant_tags = perception.get("dominant_sentiment_tags", [])
            if dominant_tags:
                st.write(f"**Overall Perception:** {', '.join(dominant_tags)}")
            if perception.get("sentiment_distribution"):
                st.json(perception["sentiment_distribution"])

            st.markdown("**Key Insights**")
            if topic.get("key_insights"):
                for insight in topic["key_insights"]:
                    if isinstance(insight, dict):
                        st.markdown(
                            f"- {insight.get('text', '')} "
                            f"({insight.get('mentions', 0)} responses, {insight.get('share', 0)}%)"
                        )
                    else:
                        st.markdown(f"- {insight}")
            else:
                st.markdown("- No insight met the threshold")

            st.markdown("**Illustrative Verbatims**")
            for quote in topic.get("illustrative_verbatims", []) or ["No verbatim available"]:
                st.markdown(f"- {quote}")

            profile_signals = topic.get("profile_signals") or []
            if profile_signals:
                st.markdown("**Profile Signals**")
                for signal in profile_signals:
                    if isinstance(signal, dict):
                        st.markdown(f"- {signal.get('characteristic')}: {signal.get('share')}")
                    else:
                        st.markdown(f"- {signal}")

    with st.expander("📝 Raw formatted markdown", expanded=False):
        st.markdown(output.get("markdown", ""))

    first_topic = topics[0].get("topic_name") if topics else None
    return output.get("executive_summary") or (f"Top topic: {first_topic}" if first_topic else "Key insights generated")


def display_executed_queries(genie_response: Dict[str, Any]) -> None:
    """Display all executed SQL queries in a prominent section."""
    attachments = genie_response.get("attachments", [])
    queries = []

    # Debug: Log the structure
    logger.info(f"Processing Genie response with {len(attachments)} attachments")

    for i, attachment in enumerate(attachments):
        logger.info(f"Attachment {i}: keys={list(attachment.keys())}")
        if "query" in attachment:
            query_data = attachment["query"]
            sql_query = query_data.get("query", "")
            statement_id = query_data.get("statement_id", "")
            logger.info(f"  - Found query with statement_id: {statement_id}")
            if sql_query:
                queries.append({
                    "sql": sql_query,
                    "statement_id": statement_id,
                    "metadata": query_data.get("query_result_metadata", {})
                })
        elif "text" in attachment:
            logger.info(f"  - Text attachment (no query)")

    if queries:
        st.markdown("### 🗄️ SQL Queries Executed")

        # Log queries if multiple
        if len(queries) > 1:
            st.caption(f"💡 {len(queries)} queries were executed")

        for i, query_info in enumerate(queries, 1):
            with st.container(border=True):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"**Query {i}** {f'of {len(queries)}' if len(queries) > 1 else ''}")
                with col2:
                    if query_info["statement_id"]:
                        st.caption(f"ID: `{query_info['statement_id'][:8]}...`")

                st.code(query_info["sql"], language="sql")

                # Show row count if available
                row_count = query_info["metadata"].get("row_count")
                if row_count is not None:
                    st.caption(f"📊 Rows returned: {row_count}")


def display_raw_genie_response(genie_response: Dict[str, Any], expand_queries: bool = True) -> str:
    """Render the raw Genie response and return a summary for chat history."""
    status = genie_response.get("status", "unknown")
    summary_text = f"Genie response status: {status}"

    if status.upper() in ["COMPLETED", "COMPLETE"]:
        st.success("✓ Raw Genie response completed")
    else:
        st.warning(f"Status: {status}")

    # Display executed queries prominently
    display_executed_queries(genie_response)

    attachments = genie_response.get("attachments", [])
    text_blocks = []
    for attachment in attachments:
        if "text" in attachment:
            content = attachment["text"].get("content", "")
            if content:
                text_blocks.append(content)

    if text_blocks:
        st.markdown("### 📝 Raw Genie Narrative")
        for block in text_blocks:
            st.markdown(block)
        summary_text = text_blocks[0]
    else:
        st.info("No raw narrative text was returned by Genie.")

    # Display query results with visualizations
    shown_any = False
    logger.info(f"Attempting to fetch results for {len(attachments)} attachments")

    for i, attachment in enumerate(attachments):
        if "query" in attachment:
            statement_id = attachment["query"].get("statement_id")
            query_description = attachment["query"].get("description", "")
            logger.info(f"Attachment {i}: Processing query with statement_id={statement_id}")

            if statement_id:
                df = fetch_statement_result(statement_id)
                if df is not None and not df.empty:
                    shown_any = True

                    # Create tabs for data view and visualization
                    tab1, tab2 = st.tabs(["📊 Visualization", "📋 Data Table"])

                    with tab1:
                        # Generate and display chart
                        chart_title = query_description or f"Query Results"

                        if PLOTLY_AVAILABLE:
                            fig = create_smart_chart(df, title=chart_title)
                            if fig:
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info("No suitable visualization available for this data.")
                        else:
                            # Fallback to native Streamlit charts
                            st.markdown(f"**{chart_title}**")
                            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
                            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

                            if numeric_cols and categorical_cols:
                                # Bar chart
                                chart_df = df.head(20)  # Limit to 20 rows
                                st.bar_chart(chart_df.set_index(categorical_cols[0])[numeric_cols[0]])
                            elif numeric_cols:
                                # Line chart
                                st.line_chart(df[numeric_cols].head(100))
                            else:
                                st.info("No numeric data available for visualization.")

                        # Show summary statistics
                        if len(df.select_dtypes(include=['number']).columns) > 0:
                            with st.expander("📈 Summary Statistics"):
                                st.dataframe(df.describe(), use_container_width=True)

                    with tab2:
                        st.caption(f"Statement ID: `{statement_id}`")
                        st.dataframe(df, use_container_width=True)

                    logger.info(f"  ✓ Displayed dataframe with {len(df)} rows")

                elif df is not None:
                    logger.warning(f"  ⚠ DataFrame is empty for {statement_id}")
                    st.info(f"Query {statement_id[:8]}... returned 0 rows")
                else:
                    logger.warning(f"  ✗ Failed to fetch data for {statement_id}")
            else:
                logger.warning(f"Attachment {i}: No statement_id found")

    if not shown_any:
        st.info("No query results available yet. Run the query or try again.")
        logger.warning("No query results were displayed")

    return summary_text

# ============================================================================
# CONFIGURATION & API FUNCTIONS
# ============================================================================

def load_configuration() -> Tuple[bool, str]:
    """Load Databricks configuration."""
    try:
        profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
        workspace_url, api_token = read_databricks_config(profile)
        space_id = get_genie_space_id()
        llm_model_name = get_env_variable("LLM_MODEL_NAME", default="")

        st.session_state.workspace_url = workspace_url
        st.session_state.api_token = api_token
        st.session_state.space_id = space_id
        st.session_state.config_loaded = True

        # Log configuration details
        logger.info(f"✓ Configuration loaded")
        logger.info(f"  Profile: {profile}")
        logger.info(f"  Workspace: {workspace_url}")
        logger.info(f"  Space ID: {space_id}")
        logger.info(f"  API Token: {'*' * 20} (configured)")

        success_message = (
            f"✓ Configuration loaded\n\nProfile: {profile}\nWorkspace: {workspace_url}"
            f"\nSpace ID: {space_id}\nLLM Model: {llm_model_name}"
        )
        return True, success_message
    except Exception as e:
        logger.error(f"Configuration error: {str(e)}")
        return False, f"✗ Configuration error: {str(e)}"

def initialize_langgraph_executor() -> bool:
    """Initialize the LangGraph executor with memory."""
    if not LANGGRAPH_AVAILABLE:
        return False

    try:
        executor = GenieGraphExecutor(persist_memory=True)
        executor.initialize_config()
        st.session_state.executor = executor
        return True
    except Exception as e:
        logger.error(f"Failed to initialize LangGraph executor: {e}")
        return False

def execute_with_langgraph_streaming_realtime(user_message: str, use_key_insights_task: bool = True):
    """Execute query using LangGraph with REAL-TIME UI updates via session state and reruns."""
    if not st.session_state.executor:
        logger.error("No executor available")
        st.session_state.execution_complete = True
        st.session_state.execution_result = None
        return

    try:
        logger.info("=" * 80)
        logger.info("🚀 STARTING REAL-TIME LANGGRAPH STREAMING EXECUTION")
        logger.info(f"User Message: {user_message}")
        logger.info(f"Mode: {'Key Insights Task' if use_key_insights_task else 'Standard Pipeline'}")
        logger.info("=" * 80)

        # Get the graph and initial state
        if use_key_insights_task:
            graph = st.session_state.executor.key_insights_graph
            initial_state = {
                "user_message": user_message,
                "conversation_id": st.session_state.conversation_id or "unknown",
                "genie_response": None,
                "topic_candidates": [],
                "llm_enrichment": None,
                "key_insights_output": None,
                "reasoning_steps": [],
                "error": None,
                "timestamp": datetime.now().isoformat(),
            }
        else:
            graph = st.session_state.executor.conversation_graph
            initial_state = {
                "user_message": user_message,
                "conversation_id": st.session_state.conversation_id or "unknown",
                "genie_response": None,
                "reasoning_steps": [],
                "error": None,
                "timestamp": datetime.now().isoformat(),
            }

        # Stream through the graph and update session state after each step
        step_index = 0
        final_state = None

        for event in graph.stream(initial_state):
            # Each event is a dict with node name as key
            for node_name, node_output in event.items():
                step_index += 1
                logger.info(f"\n📍 Node {step_index}: {node_name}")

                step_info = {
                    "name": node_name,
                    "index": step_index,
                    "timestamp": datetime.now().strftime('%H:%M:%S'),
                    "status": "completed"
                }

                # Extract SQL query if available
                if isinstance(node_output, dict):
                    genie_resp = node_output.get("genie_response")
                    if genie_resp and isinstance(genie_resp, dict):
                        attachments = genie_resp.get("attachments", [])
                        for att in attachments:
                            if "query" in att:
                                query_data = att["query"]
                                sql = query_data.get("query", "")
                                description = query_data.get("description", "")
                                row_count = query_data.get("query_result_metadata", {}).get("row_count")

                                step_info["sql"] = sql
                                step_info["description"] = description
                                step_info["row_count"] = row_count
                                logger.info(f"  SQL Query found: {description}")
                                logger.info(f"  Rows: {row_count}")
                                break

                # Add step to session state
                st.session_state.execution_steps.append(step_info)
                st.session_state.current_step_index = step_index
                final_state = node_output

                # Force a rerun to update the UI with this step
                logger.info(f"  ⚡ Triggering rerun to show step {step_index}")
                st.rerun()

        # Mark execution as complete
        logger.info(f"\n✅ STREAMING EXECUTION COMPLETED ({step_index} steps)")
        st.session_state.execution_complete = True
        st.session_state.execution_result = final_state
        st.session_state.executing = False

    except Exception as e:
        logger.error(f"❌ Streaming execution failed: {e}", exc_info=True)
        st.session_state.execution_complete = True
        st.session_state.execution_result = None
        st.session_state.executing = False


def execute_with_langgraph_streaming(user_message: str, use_key_insights_task: bool = True):
    """Execute query using LangGraph and collect steps for display."""
    if not st.session_state.executor:
        logger.error("No executor available")
        return None, []

    try:
        logger.info("=" * 80)
        logger.info("🚀 STARTING LANGGRAPH STREAMING EXECUTION")
        logger.info(f"User Message: {user_message}")
        logger.info(f"Mode: {'Key Insights Task' if use_key_insights_task else 'Standard Pipeline'}")
        logger.info("=" * 80)

        # Get the graph and initial state
        if use_key_insights_task:
            graph = st.session_state.executor.key_insights_graph
            initial_state = {
                "user_message": user_message,
                "conversation_id": st.session_state.conversation_id or "unknown",
                "genie_response": None,
                "topic_candidates": [],
                "llm_enrichment": None,
                "key_insights_output": None,
                "reasoning_steps": [],
                "error": None,
                "timestamp": datetime.now().isoformat(),
            }
        else:
            graph = st.session_state.executor.conversation_graph
            initial_state = {
                "user_message": user_message,
                "conversation_id": st.session_state.conversation_id or "unknown",
                "genie_response": None,
                "reasoning_steps": [],
                "error": None,
                "timestamp": datetime.now().isoformat(),
            }

        # Collect steps during execution
        execution_steps = []
        step_index = 0

        # Stream through the graph
        final_state = None
        for event in graph.stream(initial_state):
            # Each event is a dict with node name as key
            for node_name, node_output in event.items():
                step_index += 1
                logger.info(f"\n📍 Node {step_index}: {node_name}")

                step_info = {
                    "name": node_name,
                    "index": step_index,
                    "timestamp": datetime.now().strftime('%H:%M:%S')
                }

                # Extract SQL query if available
                if isinstance(node_output, dict):
                    genie_resp = node_output.get("genie_response")
                    if genie_resp and isinstance(genie_resp, dict):
                        attachments = genie_resp.get("attachments", [])
                        for att in attachments:
                            if "query" in att:
                                query_data = att["query"]
                                sql = query_data.get("query", "")
                                description = query_data.get("description", "")
                                row_count = query_data.get("query_result_metadata", {}).get("row_count")

                                step_info["sql"] = sql
                                step_info["description"] = description
                                step_info["row_count"] = row_count
                                logger.info(f"  SQL Query found: {description}")
                                logger.info(f"  Rows: {row_count}")
                                break

                execution_steps.append(step_info)
                final_state = node_output

        logger.info(f"\n✅ STREAMING EXECUTION COMPLETED ({step_index} steps)")
        logger.info(f"Collected {len(execution_steps)} execution steps")
        logger.info("=" * 80)

        return final_state, execution_steps

    except Exception as e:
        logger.error(f"❌ Streaming execution failed: {e}", exc_info=True)
        return None, []


def execute_with_langgraph(user_message: str, use_key_insights_task: bool = True) -> Optional[Dict[str, Any]]:
    """Execute query using LangGraph with memory and reasoning pipeline."""
    if not st.session_state.executor:
        logger.error("No executor available")
        return None

    try:
        logger.info("=" * 80)
        logger.info("🚀 STARTING LANGGRAPH EXECUTION")
        logger.info(f"User Message: {user_message}")
        logger.info(f"Mode: {'Key Insights Task' if use_key_insights_task else 'Standard Pipeline'}")
        logger.info(f"Conversation ID: {st.session_state.conversation_id}")
        logger.info("=" * 80)

        if use_key_insights_task:
            logger.info("📋 Executing Key Insights Task (3-node pipeline)")
            result = st.session_state.executor.execute_key_insights_task(
                user_message,
                st.session_state.conversation_id
            )

            # Log detailed results
            logger.info("\n📊 EXECUTION RESULT:")
            logger.info(f"  - Conversation ID: {result.get('conversation_id', 'N/A')}")
            logger.info(f"  - Error: {result.get('error', 'None')}")
            logger.info(f"  - Key Insights Output: {'Present' if result.get('key_insights_output') else 'None'}")
            logger.info(f"  - Genie Response: {'Present' if result.get('genie_response') else 'None'}")

            # Log reasoning steps
            reasoning_steps = result.get("reasoning_steps", [])
            logger.info(f"\n🧠 REASONING STEPS ({len(reasoning_steps)} steps):")
            for idx, step in enumerate(reasoning_steps, 1):
                logger.info(f"  {idx}. {step.get('name', 'Unknown')}")
                logger.info(f"     Status: {step.get('status', 'Unknown')}")
                if step.get('details'):
                    logger.info(f"     Details: {step.get('details')}")

            # Fallback when key-insights contract cannot be produced.
            if not result.get("key_insights_output") and not result.get("genie_response"):
                logger.warning("⚠️ Key Insights task returned no output; falling back to standard pipeline")
                return st.session_state.executor.execute(user_message, st.session_state.conversation_id)
        else:
            logger.info("📋 Executing Standard Pipeline (7-node)")
            result = st.session_state.executor.execute(user_message, st.session_state.conversation_id)

            # Log reasoning steps
            reasoning_steps = result.get("reasoning_steps", [])
            logger.info(f"\n🧠 REASONING STEPS ({len(reasoning_steps)} steps):")
            for idx, step in enumerate(reasoning_steps, 1):
                logger.info(f"  {idx}. {step.get('name', 'Unknown')}")
                logger.info(f"     Status: {step.get('status', 'Unknown')}")
                if step.get('details'):
                    logger.info(f"     Details: {step.get('details')}")

        logger.info("\n✅ LANGGRAPH EXECUTION COMPLETED")
        logger.info("=" * 80)
        return result
    except Exception as e:
        logger.error(f"❌ LangGraph execution failed: {e}", exc_info=True)
        return None


def execute_with_reasoning_agent_with_display(user_message: str, display_container):
    """Execute reasoning agent and display steps in real-time using write_stream."""
    from planner.schemas import ThinkingStep, FinalAnswer

    if not st.session_state.executor:
        logger.error("No executor available")
        return None

    use_routing = st.session_state.get("use_routing", False)

    logger.info("=" * 80)
    logger.info("🤖 STARTING REASONING AGENT WITH LIVE DISPLAY")
    logger.info(f"User Message: {user_message}")
    logger.info(f"Routing Enabled: {use_routing}")
    logger.info("=" * 80)

    thinking_steps = []
    final_answer = None

    # Display header
    with display_container:
        st.markdown("### 🧠 Thinking Process")
        if use_routing:
            st.caption("🔀 Routing enabled - auto-selected appropriate space")

        steps_placeholder = st.container()

    try:
        # Stream through thinking steps
        for event in st.session_state.executor.execute_reasoning_agent(user_message, use_router=use_routing):
            if isinstance(event, ThinkingStep):
                thinking_steps.append(event)

                # Log each thinking step
                logger.info(f"\n💭 THINKING STEP #{len(thinking_steps)}:")
                logger.info(f"   Type: {event.type}")
                logger.info(f"   Title: {event.title}")
                if event.type == "sql":
                    logger.info(f"   SQL Query:\n{event.sql}")
                    logger.info(f"   Row Count: {event.row_count}")
                elif event.type == "reflection":
                    logger.info(f"   Reflection: {event.message}")
                elif event.type == "error":
                    logger.error(f"   Error: {event.message}")

                # Update display immediately
                with steps_placeholder:
                    # Clear and redisplay all steps
                    for idx, step in enumerate(thinking_steps, 1):
                        if step.type == "reflection":
                            st.info(f"💭 {step.message}")
                        elif step.type == "query":
                            st.success(f"**{idx}.** ✓ {step.title}")
                        elif step.type == "sql":
                            with st.expander(f"✓ 📊 Query {idx}: {step.title} ({step.row_count} rows)", expanded=False):
                                st.code(step.sql, language="sql")
                        elif step.type == "error":
                            st.error(f"✗ {step.message}")

            elif isinstance(event, FinalAnswer):
                final_answer = event
                logger.info("\n✨ FINAL ANSWER RECEIVED:")
                logger.info(f"   Queries Executed: {event.queries_executed}")
                logger.info(f"   Total Rows: {event.total_rows}")
                logger.info(f"   Content Length: {len(event.content)} chars")

        logger.info(f"\n📊 REASONING AGENT SUMMARY:")
        logger.info(f"   Total Thinking Steps: {len(thinking_steps)}")
        logger.info(f"   Final Answer Generated: {'Yes' if final_answer else 'No'}")
        logger.info("=" * 80)

        return {
            "thinking_steps": thinking_steps,
            "final_answer": final_answer,
            "content": final_answer.content if final_answer else "No answer generated",
        }

    except Exception as e:
        logger.error(f"❌ Reasoning agent execution failed: {e}", exc_info=True)
        with display_container:
            st.error(f"❌ Execution failed: {e}")
        return None


def execute_with_reasoning_agent(user_message: str, thinking_container, result_container):
    """Execute query using the reasoning agent with streaming thinking trace."""
    from planner.schemas import ThinkingStep, FinalAnswer

    if not st.session_state.executor:
        logger.error("No executor available")
        return None

    thinking_steps = []
    final_answer = None
    use_routing = st.session_state.get("use_routing", False)

    logger.info("=" * 80)
    logger.info("🤖 STARTING REASONING AGENT EXECUTION")
    logger.info(f"User Message: {user_message}")
    logger.info(f"Routing Enabled: {use_routing}")
    logger.info("=" * 80)

    try:
        # Collect all thinking steps first
        for event in st.session_state.executor.execute_reasoning_agent(user_message, use_router=use_routing):
            if isinstance(event, ThinkingStep):
                thinking_steps.append(event)
                # Log each thinking step as it happens
                logger.info(f"\n💭 THINKING STEP #{len(thinking_steps)}:")
                logger.info(f"   Type: {event.type}")
                logger.info(f"   Title: {event.title}")
                if event.type == "sql":
                    logger.info(f"   SQL Query:\n{event.sql}")
                    logger.info(f"   Row Count: {event.row_count}")
                elif event.type == "reflection":
                    logger.info(f"   Reflection: {event.message}")
                elif event.type == "error":
                    logger.error(f"   Error: {event.message}")
            elif isinstance(event, FinalAnswer):
                final_answer = event
                logger.info("\n✨ FINAL ANSWER RECEIVED:")
                logger.info(f"   Queries Executed: {event.queries_executed}")
                logger.info(f"   Total Rows: {event.total_rows}")
                logger.info(f"   Content Length: {len(event.content)} chars")

        # Display thinking steps in collapsible expander
        if thinking_steps:
            with thinking_container.container():
                with st.expander("🧠 View Thinking Steps", expanded=True):
                    if use_routing:
                        st.caption("🔀 Routing enabled - auto-selected appropriate space")

                    for idx, step in enumerate(thinking_steps, 1):
                        if step.type == "query":
                            st.markdown(f"**{idx}.** ✓ {step.title}")
                        elif step.type == "sql":
                            with st.expander(f"📊 Query {idx}: {step.title} ({step.row_count} rows)", expanded=False):
                                st.code(step.sql, language="sql")
                        elif step.type == "reflection":
                            st.info(f"💭 {step.message}")
                        elif step.type == "error":
                            st.error(f"✗ {step.message}")

        # Display final answer prominently
        if final_answer:
            with result_container.container():
                st.markdown("---")
                st.markdown(final_answer.content)

                # Show metrics in compact format
                col1, col2, col3 = st.columns([1, 1, 4])
                with col1:
                    st.metric("Queries", final_answer.queries_executed)
                with col2:
                    st.metric("Rows", final_answer.total_rows)

        logger.info(f"\n📊 REASONING AGENT SUMMARY:")
        logger.info(f"   Total Thinking Steps: {len(thinking_steps)}")
        logger.info(f"   Final Answer Generated: {'Yes' if final_answer else 'No'}")
        logger.info("=" * 80)

        return {
            "thinking_steps": thinking_steps,
            "final_answer": final_answer,
            "content": final_answer.content if final_answer else "No answer generated",
        }

    except Exception as e:
        logger.error(f"❌ Reasoning agent execution failed: {e}", exc_info=True)
        with result_container.container():
            st.error(f"❌ Execution failed: {e}")
        return None

def create_smart_chart(df: pd.DataFrame, title: str = "Data Visualization"):
    """Automatically create an appropriate chart based on DataFrame structure."""
    if df is None or df.empty or not PLOTLY_AVAILABLE:
        return None

    # Limit to first 100 rows for performance
    df_plot = df.head(100)

    # Detect numeric and categorical columns
    numeric_cols = df_plot.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df_plot.select_dtypes(include=['object', 'category']).columns.tolist()

    if not numeric_cols:
        return None

    fig = None

    # Case 1: Time series (date column + numeric)
    date_cols = [col for col in df_plot.columns if 'date' in col.lower() or 'time' in col.lower()]
    if date_cols and numeric_cols:
        date_col = date_cols[0]
        value_col = numeric_cols[0]
        fig = px.line(df_plot, x=date_col, y=value_col, title=title,
                     labels={date_col: date_col.replace('_', ' ').title(),
                            value_col: value_col.replace('_', ' ').title()})

    # Case 2: Category + numeric (bar chart)
    elif categorical_cols and numeric_cols:
        cat_col = categorical_cols[0]
        num_col = numeric_cols[0]

        # If too many categories, take top 10
        if df_plot[cat_col].nunique() > 10:
            top_categories = df_plot.groupby(cat_col)[num_col].sum().nlargest(10).index
            df_plot = df_plot[df_plot[cat_col].isin(top_categories)]

        fig = px.bar(df_plot, x=cat_col, y=num_col, title=title,
                    labels={cat_col: cat_col.replace('_', ' ').title(),
                           num_col: num_col.replace('_', ' ').title()})

    # Case 3: Multiple numeric columns (grouped bar or line)
    elif len(numeric_cols) >= 2:
        if len(categorical_cols) > 0:
            # Grouped bar chart
            cat_col = categorical_cols[0]
            fig = px.bar(df_plot, x=cat_col, y=numeric_cols[:3], title=title, barmode='group')
        else:
            # Line chart with multiple series
            fig = go.Figure()
            for col in numeric_cols[:3]:
                fig.add_trace(go.Scatter(y=df_plot[col], name=col, mode='lines+markers'))
            fig.update_layout(title=title, xaxis_title="Index", yaxis_title="Value")

    # Case 4: Distribution (single numeric column)
    elif len(numeric_cols) == 1:
        num_col = numeric_cols[0]
        if len(df_plot) > 20:
            fig = px.histogram(df_plot, x=num_col, title=f"{title} - Distribution",
                             labels={num_col: num_col.replace('_', ' ').title()})
        else:
            fig = px.bar(df_plot, y=num_col, title=title)

    if fig:
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(size=12),
            height=400
        )

    return fig


def fetch_statement_result(statement_id: str) -> Optional[pd.DataFrame]:
    """Fetch a statement result from Databricks SQL API and return a DataFrame."""
    if not statement_id or not st.session_state.workspace_url or not st.session_state.api_token:
        return None

    headers = {
        "Authorization": f"Bearer {st.session_state.api_token}",
        "Content-Type": "application/json"
    }

    statement_url = (
        f"{st.session_state.workspace_url}/api/2.0/sql/statements/{statement_id}"
    )

    try:
        resp = requests.get(statement_url, headers=headers, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as e:
        logger.warning(f"Failed to fetch statement {statement_id}: {e}")
        st.error(f"❌ Failed to fetch results for {statement_id[:8]}...: {e}")
        return None

    status = payload.get("status", {}).get("state") or payload.get("status")
    if status and str(status).upper() not in ["SUCCEEDED", "FINISHED", "COMPLETED"]:
        # Show the error message if query failed
        error_message = payload.get("status", {}).get("error", {}).get("message", "Unknown error")
        logger.warning(f"Query {statement_id} failed with status {status}: {error_message}")
        st.warning(f"⚠️ Query {statement_id[:8]}... status: {status}")
        if error_message and error_message != "Unknown error":
            st.error(f"Error: {error_message}")
        return None

    def extract_column_names(source_payload: Dict[str, Any]) -> list:
        """Extract column names from Databricks SQL response variants."""
        result_obj = source_payload.get("result", {}) if isinstance(source_payload, dict) else {}
        manifest_obj = source_payload.get("manifest", {}) if isinstance(source_payload, dict) else {}

        schema_candidates = [
            result_obj.get("schema", {}).get("columns"),
            manifest_obj.get("schema", {}).get("columns"),
            source_payload.get("schema", {}).get("columns") if isinstance(source_payload.get("schema"), dict) else None,
            source_payload.get("schema") if isinstance(source_payload.get("schema"), list) else None,
            result_obj.get("column_name"),
            source_payload.get("column_name"),
        ]

        for candidate in schema_candidates:
            if not isinstance(candidate, list) or not candidate:
                continue

            names = []
            for col in candidate:
                if isinstance(col, dict):
                    name = col.get("name") or col.get("column_name")
                    if name:
                        names.append(str(name))
                elif col is not None:
                    names.append(str(col))
            if names:
                return names
        return []

    def build_dataframe(rows: Any, col_names: list) -> Optional[pd.DataFrame]:
        """Build DataFrame from list rows while preserving best-effort column labels."""
        if not isinstance(rows, list) or not rows:
            return None

        if isinstance(rows[0], dict):
            df = pd.DataFrame(rows)
            if col_names:
                ordered = [c for c in col_names if c in df.columns]
                remainder = [c for c in df.columns if c not in ordered]
                return df[ordered + remainder]
            return df

        if not isinstance(rows[0], list):
            return None

        row_width = len(rows[0])
        names = list(col_names)
        if not names:
            names = [f"col_{i+1}" for i in range(row_width)]
        elif len(names) < row_width:
            names.extend([f"col_{i+1}" for i in range(len(names), row_width)])
        elif len(names) > row_width:
            names = names[:row_width]
        return pd.DataFrame(rows, columns=names)

    result = payload.get("result", {})
    col_names = extract_column_names(payload)

    # Debug logging
    logger.info(f"Statement {statement_id[:8]}... - Status: {status}")
    logger.info(f"  result keys: {list(result.keys()) if result else 'None'}")
    logger.info(f"  col_names found: {len(col_names)}")

    data = result.get("data_array") or result.get("data")
    logger.info(f"  data type: {type(data)}, length: {len(data) if data else 0}")

    df_inline = build_dataframe(data, col_names)
    if df_inline is not None:
        logger.info(f"  ✓ Built DataFrame with {len(df_inline)} rows")
        return df_inline

    # Fallback: fetch first chunk if available
    if result.get("chunks"):
        chunk_url = (
            f"{st.session_state.workspace_url}/api/2.0/sql/statements/{statement_id}"
            f"/result/chunks/0"
        )
        try:
            chunk_resp = requests.get(chunk_url, headers=headers, timeout=30)
            chunk_resp.raise_for_status()
            chunk_payload = chunk_resp.json()
            chunk_data = chunk_payload.get("data_array") or chunk_payload.get("data")
            chunk_col_names = col_names or extract_column_names(chunk_payload)
            df_chunk = build_dataframe(chunk_data, chunk_col_names)
            if df_chunk is not None:
                return df_chunk
        except Exception as e:
            logger.warning(f"Failed to fetch chunk for {statement_id}: {e}")

    return None

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================
with st.sidebar:
    st.title("⚙️ Configuration & Memory")

    # Mode selection
    st.subheader("🎯 Execution Mode")
    use_langgraph = st.toggle(
        "Use LangGraph with Memory",
        value=st.session_state.use_langgraph,
        help="Show 7-step reasoning pipeline with memory system"
    )
    st.session_state.use_langgraph = use_langgraph

    use_key_insights_task = st.toggle(
        "Use 3-node Key Insights task",
        value=st.session_state.use_key_insights_task,
        help="Genie call -> post-processing -> Key Insights by Topic formatter"
    )
    st.session_state.use_key_insights_task = use_key_insights_task

    use_reasoning_agent = st.toggle(
        "Use Reasoning Agent Mode",
        value=st.session_state.get("use_reasoning_agent", False),
        help="LLM plans sub-queries → Genie executes → Adaptive replanning → Final synthesis"
    )
    st.session_state.use_reasoning_agent = use_reasoning_agent

    if use_reasoning_agent:
        use_routing = st.toggle(
            "Enable Automatic Routing",
            value=st.session_state.get("use_routing", False),
            help="LLM automatically selects the best Genie space for each question"
        )
        st.session_state.use_routing = use_routing
    else:
        st.session_state.use_routing = False

    if not st.session_state.config_loaded:
        # Show current environment before loading
        current_profile = os.getenv("DATABRICKS_PROFILE", "NOT SET")
        st.caption(f"🔍 Current DATABRICKS_PROFILE: `{current_profile}`")

        if st.button("Load Configuration", use_container_width=True):
            success, message = load_configuration()
            if success:
                st.success(message)
                if use_langgraph and LANGGRAPH_AVAILABLE:
                    if initialize_langgraph_executor():
                        st.success("✓ LangGraph executor initialized")
                    else:
                        st.warning("⚠ Could not initialize LangGraph executor")
                st.rerun()
            else:
                st.error(message)
    else:
        st.success("✓ Configuration loaded")

        # Show diagnostic info
        current_profile = os.getenv("DATABRICKS_PROFILE", "NOT SET")
        st.caption(f"🔍 Profile: `{current_profile}`")

        if st.session_state.workspace_url:
            workspace_name = st.session_state.workspace_url.split('.')[-3]
            st.caption(f"**Workspace:** {workspace_name}")
            st.caption(f"**Full URL:** {st.session_state.workspace_url}")
            logger.info(f"Workspace loaded: {st.session_state.workspace_url}")

        if st.session_state.space_id:
            st.caption(f"**Space ID:** {st.session_state.space_id}")
            logger.info(f"Space ID loaded: {st.session_state.space_id}")
            print(f"✓ Space ID: {st.session_state.space_id}")  # Also print to console
    # Lazy init: if user enables LangGraph after config load, initialize executor automatically.
    if (
        st.session_state.config_loaded
        and use_langgraph
        and LANGGRAPH_AVAILABLE
        and st.session_state.executor is None
    ):
        if initialize_langgraph_executor():
            st.success("✓ LangGraph executor initialized")
        else:
            st.warning("⚠ LangGraph executor not initialized. Previous Sessions may be unavailable.")

    st.divider()

    # Memory Settings
    st.subheader("🧠 Memory Settings")
    if not use_langgraph:
        st.info("Enable 'Use LangGraph with Memory' to view memory stats.")
    elif not st.session_state.config_loaded:
        st.info("Load configuration to initialize memory stats.")
    elif not st.session_state.executor:
        st.warning("LangGraph executor is not initialized.")
    elif not st.session_state.executor.memory:
        st.warning("Executor initialized without memory backend.")
    else:
        display_memory_stats(st.session_state.executor)
        st.caption(
            f"**Post-processing model:** {get_env_variable('LLM_MODEL_NAME', default='')}"
        )

    st.divider()

    # Chat Settings
    st.subheader("⚙️ Chat Settings")
    max_retries = st.slider(
        "Max Polling Retries",
        min_value=10,
        max_value=120,
        value=60,
        step=10
    )

    retry_interval = st.slider(
        "Polling Interval (seconds)",
        min_value=1,
        max_value=5,
        value=1,
        step=1
    )

    st.divider()

    # Conversation Management
    st.subheader("Conversation")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 New Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.conversation_id = None
            if st.session_state.executor and st.session_state.executor.memory:
                st.session_state.executor.memory.clear_short_term_memory()
            st.rerun()

    with col2:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # View logs button
    if st.button("📋 View Full Logs", use_container_width=True):
        st.session_state.show_logs = not st.session_state.get("show_logs", False)
        st.rerun()

    if st.session_state.conversation_id:
        st.caption(f"**Conversation ID:** {st.session_state.conversation_id[:8]}...")

    st.divider()

    # Previous Sessions
    st.subheader("📜 Previous Sessions")

    if not use_langgraph:
        st.info("Enable 'Use LangGraph with Memory' to view previous sessions.")
    elif not st.session_state.config_loaded:
        st.info("Load configuration to access previous sessions.")
    elif not st.session_state.executor:
        st.warning("LangGraph executor is not initialized, so previous sessions cannot be loaded yet.")
    elif not st.session_state.executor.memory:
        st.warning("Memory backend unavailable for session history.")
    else:
        previous_sessions = st.session_state.executor.memory.get_all_sessions(limit=5)

        with st.expander("🧪 Session Debug", expanded=False):
            stats = st.session_state.executor.memory.get_memory_stats()
            st.caption(f"persist_dir: {stats.get('persist_directory')}")
            st.caption(f"chromadb_available: {stats.get('chromadb_available')}")
            st.caption(f"chromadb_import_error: {stats.get('chromadb_import_error') or 'None'}")
            st.caption(f"persisted_short_term: {stats.get('persisted_short_term', 0)}")
            st.caption(f"persisted_long_term: {stats.get('persisted_long_term', 0)}")
            st.caption(f"sessions_detected: {len(previous_sessions)}")

        if previous_sessions:
            for session in previous_sessions:
                session_id = session.get("conversation_id", "unknown")
                message_count = session.get("message_count", 0)
                last_updated = session.get("last_updated", "")

                # Format timestamp for display
                try:
                    if last_updated:
                        from datetime import datetime
                        dt = datetime.fromisoformat(last_updated)
                        formatted_time = dt.strftime("%b %d, %H:%M")
                    else:
                        formatted_time = "Unknown"
                except Exception:
                    formatted_time = last_updated[:16] if last_updated else "Unknown"

                # Create a button to load this session
                col_btn, col_info = st.columns([2, 1])
                with col_btn:
                    session_label = f"💬 {session_id[:8]}... ({message_count} msgs)"
                    if st.button(session_label, key=f"session_{session_id}", use_container_width=True):
                        # Load this session
                        st.session_state.conversation_id = session_id
                        if st.session_state.executor and st.session_state.executor.memory:
                            st.session_state.executor.memory.start_conversation(session_id)

                            # Retrieve session messages and populate messages list
                            session_messages = st.session_state.executor.memory.get_session_messages(session_id)

                            # Clear current messages and load previous session
                            st.session_state.messages = []

                            for msg in session_messages:
                                content = msg.get("content", "")
                                metadata = msg.get("metadata", {})
                                timestamp = msg.get("timestamp", "")

                                # Try to parse timestamp to a readable format
                                try:
                                    if timestamp:
                                        from datetime import datetime
                                        dt = datetime.fromisoformat(timestamp)
                                        display_time = dt.strftime("%H:%M:%S")
                                    else:
                                        display_time = ""
                                except Exception:
                                    display_time = timestamp[:8] if timestamp else ""

                                st.session_state.messages.append({
                                    "role": "user" if "user" in str(metadata.get("type", "")).lower() else "assistant",
                                    "content": content,
                                    "timestamp": display_time,
                                    "date": timestamp[:10] if timestamp else ""
                                })

                        st.rerun()

                with col_info:
                    st.caption(f"_{formatted_time}_")
        else:
            st.info("No previous sessions found. Start a new conversation!")

    st.divider()

    # Display logs in sidebar
    if st.session_state.config_loaded:
        display_logs_sidebar()

    st.divider()

    # Daily Summary in sidebar
    st.subheader("📅 Daily Summary")
    if not st.session_state.messages:
        st.info("No messages yet. Ask a question to see daily summaries.")
    else:
        summary_df = build_daily_summary(st.session_state.messages)
        total_messages = len(st.session_state.messages)
        total_user = sum(1 for m in st.session_state.messages if m.get("role") == "user")
        total_assistant = sum(1 for m in st.session_state.messages if m.get("role") == "assistant")
        total_days = summary_df["date"].nunique() if not summary_df.empty else 0

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Messages", total_messages)
            st.metric("User", total_user)
        with col2:
            st.metric("Assistant", total_assistant)
            st.metric("Days", total_days)

        if not summary_df.empty:
            with st.expander("View Details", expanded=False):
                st.dataframe(summary_df, use_container_width=True)

    st.divider()

# ============================================================================
# MAIN CHAT INTERFACE
# ============================================================================

# Check if we should show the logs viewer
if st.session_state.get("show_logs", False):
    show_full_log_viewer()
    if st.button("← Back to Chat"):
        st.session_state.show_logs = False
        st.rerun()
    st.stop()

st.title("🧠 Databricks Genie Chat with LangGraph Memory")
st.caption("Interactive chat with visible 7-step reasoning pipeline and persistent memory")

if not st.session_state.config_loaded:
    st.warning("⚠️ Configuration not loaded. Please load it from the sidebar.")
    st.stop()

# Display chat history
chat_container = st.container()
with chat_container:
    if not st.session_state.messages:
        st.info("💬 Start a conversation by asking a question or selecting an example")
    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                # Display thinking steps if available (for assistant messages)
                if message["role"] == "assistant" and message.get("data"):
                    data = message["data"]

                    # Display thinking steps for reasoning agent
                    if data.get("thinking_steps"):
                        with st.expander(f"🧠 View Thinking Steps ({len(data['thinking_steps'])} steps)", expanded=False):
                            for idx, step in enumerate(data['thinking_steps'], 1):
                                if step.type == "reflection":
                                    st.info(f"💭 {step.message}")
                                elif step.type == "query":
                                    st.success(f"**{idx}.** ✓ {step.title}")
                                elif step.type == "sql":
                                    with st.expander(f"📊 Query {idx}: {step.title} ({step.row_count} rows)", expanded=False):
                                        st.code(step.sql, language="sql")
                                elif step.type == "error":
                                    st.error(f"✗ {step.message}")

                    # Display reasoning steps for LangGraph
                    if data.get("reasoning_steps"):
                        reasoning_steps = data["reasoning_steps"]
                        with st.expander(f"🧠 View Reasoning Steps ({len(reasoning_steps)} steps)", expanded=False):
                            for idx, step in enumerate(reasoning_steps, 1):
                                st.markdown(f"**{idx}.** {step.get('name', 'Unknown step')}")
                                if step.get('details'):
                                    st.json(step['details'])

                # Display message content
                st.markdown(message["content"])
                if message.get("timestamp"):
                    st.caption(f"_{message['timestamp']}_")

# Input area
st.divider()

col1, col2 = st.columns([10, 1])

with col1:
    user_input = st.chat_input(
        "Ask me anything about your data...",
        key="chat_input"
    )

with col2:
    if st.button("⚙️", help="Settings"):
        pass

# Process user input
if st.session_state.pending_question:
    user_input = st.session_state.pending_question
    st.session_state.pending_question = None

# Start execution if new input received
if user_input:
    # Add user message to history
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
        "timestamp": timestamp,
        "date": datetime.now().date().isoformat()
    })

    logger.info("\n" + "=" * 80)
    logger.info("💬 NEW USER MESSAGE RECEIVED")
    logger.info(f"   User Input: {user_input}")
    logger.info(f"   Timestamp: {timestamp}")
    logger.info(f"   LangGraph Mode: {st.session_state.use_langgraph}")
    logger.info(f"   Key Insights Task: {st.session_state.use_key_insights_task}")
    logger.info(f"   Reasoning Agent: {st.session_state.get('use_reasoning_agent', False)}")
    logger.info("=" * 80 + "\n")

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)
        st.caption(f"_{timestamp}_")

    # Store pending execution
    st.session_state.pending_execution = {
        "user_input": user_input,
        "timestamp": timestamp,
        "mode": "reasoning_agent" if st.session_state.get("use_reasoning_agent", False) else "langgraph"
    }

# Display and execute pending work (runs on every render including after reruns)
if hasattr(st.session_state, 'pending_execution') and st.session_state.pending_execution:
    pending = st.session_state.pending_execution
    user_input = pending["user_input"]
    timestamp = pending["timestamp"]

    # Process with LangGraph or standard API
    if st.session_state.use_langgraph and st.session_state.executor:
        with st.chat_message("assistant"):
            # Check if reasoning agent mode is enabled
            if st.session_state.get("use_reasoning_agent", False):
                logger.info("Executing reasoning agent")

                # Create containers for display OUTSIDE of status
                thinking_container = st.container()
                results_container = st.container()

                # Execute with status indicator showing LIVE progress
                with st.status("🧠 Thinking...", expanded=True) as status:
                    # Execute and collect results
                    from planner.schemas import ThinkingStep, FinalAnswer

                    thinking_steps = []
                    final_answer = None
                    use_routing = st.session_state.get("use_routing", False)

                    try:
                        # Show progress as each step completes
                        for event in st.session_state.executor.execute_reasoning_agent(user_input, use_router=use_routing):
                            if isinstance(event, ThinkingStep):
                                thinking_steps.append(event)

                                # Display progress update immediately
                                if event.type == "reflection":
                                    st.write(f"💭 {event.message}")
                                elif event.type == "query":
                                    st.write(f"✓ Executing: {event.title}")
                                elif event.type == "sql":
                                    st.write(f"📊 Query {len([s for s in thinking_steps if s.type == 'sql'])}: {event.title} → {event.row_count} rows")
                                elif event.type == "error":
                                    st.write(f"✗ Error: {event.message}")

                                logger.info(f"\n💭 THINKING STEP #{len(thinking_steps)}: {event.type} - {event.title}")
                            elif isinstance(event, FinalAnswer):
                                final_answer = event
                                st.write(f"✨ Synthesizing final answer from {event.queries_executed} queries...")
                                logger.info(f"\n✨ FINAL ANSWER: {event.queries_executed} queries, {event.total_rows} rows")

                        status.update(label=f"✅ Complete! ({len(thinking_steps)} steps, {final_answer.queries_executed if final_answer else 0} queries)", state="complete", expanded=False)

                        result = {
                            "thinking_steps": thinking_steps,
                            "final_answer": final_answer,
                            "content": final_answer.content if final_answer else "No answer generated"
                        }
                    except Exception as e:
                        logger.error(f"❌ Execution failed: {e}", exc_info=True)
                        status.update(label="❌ Execution failed", state="error")
                        result = None

                # Display thinking steps in expander OUTSIDE status widget
                if result and result.get("thinking_steps"):
                    with thinking_container:
                        with st.expander(f"🧠 View Thinking Steps ({len(result['thinking_steps'])} steps)", expanded=True):
                            if use_routing:
                                st.caption("🔀 Routing enabled - auto-selected appropriate space")

                            for idx, step in enumerate(result['thinking_steps'], 1):
                                if step.type == "reflection":
                                    st.info(f"💭 {step.message}")
                                elif step.type == "query":
                                    st.success(f"**{idx}.** ✓ {step.title}")
                                elif step.type == "sql":
                                    with st.expander(f"📊 Query {idx}: {step.title} ({step.row_count} rows)", expanded=False):
                                        st.code(step.sql, language="sql")
                                elif step.type == "error":
                                    st.error(f"✗ {step.message}")

                # Display final answer
                if result and result.get("final_answer"):
                    final_answer = result["final_answer"]

                    with results_container:
                        st.markdown("---")
                        st.markdown(final_answer.content)

                        # Show metrics
                        col1, col2, col3 = st.columns([1, 1, 4])
                        with col1:
                            st.metric("Queries", final_answer.queries_executed)
                        with col2:
                            st.metric("Rows", final_answer.total_rows)

                    assistant_summary = final_answer.content

                    # Add to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": assistant_summary,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "date": datetime.now().date().isoformat(),
                        "data": result
                    })

                    # Clear pending execution
                    st.session_state.pending_execution = None

                    # Rerun to show complete conversation
                    st.rerun()
                else:
                    st.error("Failed to process query with reasoning agent")
                    st.session_state.pending_execution = None

            else:
                logger.info("About to execute with langgraph - showing REAL-TIME progress")

                # Determine pipeline steps
                if st.session_state.use_key_insights_task:
                    step_definitions = [
                        ("🔴", "Genie Call", "Calling Databricks Genie endpoint"),
                        ("🟠", "Post Processing", "LLM enriches and filters candidate topics"),
                        ("🟢", "Formatter", "Formatting as Key Insights by Topic"),
                    ]
                else:
                    step_definitions = NODE_DEFINITIONS

                # Check if we're currently executing
                if not st.session_state.executing and not st.session_state.execution_complete:
                    # Start new execution
                    logger.info("🚀 Starting NEW real-time execution")
                    st.session_state.executing = True
                    st.session_state.execution_steps = []
                    st.session_state.execution_complete = False
                    st.session_state.execution_result = None
                    st.session_state.current_step_index = 0

                    # Trigger execution in background
                    execute_with_langgraph_streaming_realtime(
                        user_input,
                        st.session_state.use_key_insights_task
                    )

                # Display thinking process header
                thinking_header = st.empty()
                if st.session_state.execution_complete:
                    thinking_header.markdown("### ✅ Thinking Complete")
                elif st.session_state.executing:
                    thinking_header.markdown(f"### 🧠 Thinking... ({len(st.session_state.execution_steps)}/{len(step_definitions)} steps)")
                else:
                    thinking_header.markdown("### 🧠 Thinking Process")

                # Display all steps with real-time updates
                for i, (emoji, title, desc) in enumerate(step_definitions):
                    step_key = f"step_{i}_{timestamp}"

                    # Check if this step has been completed
                    completed_step = None
                    if i < len(st.session_state.execution_steps):
                        completed_step = st.session_state.execution_steps[i]

                    # Initialize session state for collapse
                    if step_key not in st.session_state:
                        st.session_state[step_key] = False

                    if completed_step:
                        # Show completed step with collapsible details
                        if st.button(
                            f"✓ {emoji} {title}",
                            key=f"btn_{step_key}",
                            use_container_width=True,
                            type="primary"
                        ):
                            st.session_state[step_key] = not st.session_state[step_key]

                        # Show details if expanded
                        if st.session_state[step_key]:
                            with st.container():
                                st.caption(desc)

                                if completed_step.get("sql"):
                                    with st.expander("📝 SQL Query", expanded=False):
                                        st.code(completed_step["sql"], language="sql")

                                if completed_step.get("description"):
                                    st.write(f"**Description:** {completed_step['description']}")

                                if completed_step.get("row_count") is not None:
                                    st.metric("Rows Returned", completed_step["row_count"])

                    elif i == st.session_state.current_step_index:
                        # Currently executing this step
                        st.markdown(f"""
                        <div style="padding: 10px; margin: 5px 0; border-left: 3px solid #d29922; background-color: #fff8e1; animation: pulse 1.5s infinite;">
                            <span style="color: #d29922;">⚙️ {emoji} {title}</span><br>
                            <small style="color: #7f6003;">{desc}</small>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        # Pending step
                        st.markdown(f"""
                        <div style="padding: 10px; margin: 5px 0; border-left: 3px solid #6c757d; background-color: #f8f9fa; opacity: 0.5;">
                            <span style="color: #6c757d;">⏳ {emoji} {title}</span><br>
                            <small style="color: #9aa4b2;">{desc}</small>
                        </div>
                        """, unsafe_allow_html=True)

                # Get result when execution is complete
                result = st.session_state.execution_result if st.session_state.execution_complete else None

                logger.info(f"\n📊 EXECUTION STATUS: Complete={st.session_state.execution_complete}, Steps={len(st.session_state.execution_steps)}")

                if result:
                    if result.get("conversation_id") and result.get("conversation_id") != "unknown":
                        st.session_state.conversation_id = result.get("conversation_id")

                    # Show execution summary
                    reasoning_steps = result.get("reasoning_steps", [])
                    completed_count = len([s for s in reasoning_steps if s.get("status") == "SUCCESS"])
                    failed_count = len([s for s in reasoning_steps if s.get("status") in ["ERROR", "FAILED"]])

                    # Brief execution summary
                    summary_cols = st.columns([1, 1, 1])
                    with summary_cols[0]:
                        st.metric("Steps Completed", f"{completed_count}/{len(reasoning_steps)}")
                    with summary_cols[1]:
                        st.metric("Status", "✓ Success" if failed_count == 0 else "⚠ Partial")
                    with summary_cols[2]:
                        execution_time = result.get("execution_time", "N/A")
                        st.metric("Time", f"{execution_time}s" if isinstance(execution_time, (int, float)) else execution_time)

                    # Display reasoning pipeline in collapsible expander
                    with st.expander("🧠 View Thinking Steps Details", expanded=False):
                        if st.session_state.use_key_insights_task:
                            display_key_insights_pipeline(reasoning_steps)
                        else:
                            display_reasoning_pipeline(reasoning_steps)

                    # Display results prominently
                    st.markdown("---")
                    st.subheader("📊 Results")

                    fallback_status = get_verbatim_fallback_status(result.get("reasoning_steps", []))
                    if fallback_status["missing_count"] > 0:
                        if fallback_status["used"]:
                            st.success(
                                f"✓ Verbatim fallback call used for {fallback_status['missing_count']} topic(s)"
                            )
                        else:
                            st.warning(
                                f"⚠ Verbatims were missing for {fallback_status['missing_count']} topic(s); fallback did not fill them"
                            )

                    if result.get("error"):
                        st.error(f"Task error: {result.get('error')}")

                    key_insights_output = result.get("key_insights_output")
                    assistant_summary = f"Response processed via LangGraph ({len(result.get('reasoning_steps', []))} reasoning steps)"
                    llm_enrichment = result.get("llm_enrichment")
                    if llm_enrichment:
                        with st.expander("🤖 LLM enrichment metadata", expanded=False):
                            st.json({
                                "status": llm_enrichment.get("status"),
                                "model_name": llm_enrichment.get("model_name"),
                                "reason": llm_enrichment.get("reason"),
                            })

                    genie_response = result.get("genie_response")
                    if key_insights_output and key_insights_output.get("markdown") and genie_response:
                        insights_tab, raw_tab = st.tabs([
                            "✨ Key Insights",
                            "📊 Data & Visualizations",
                        ])
                        with insights_tab:
                            assistant_summary = display_key_insights_output(key_insights_output)
                        with raw_tab:
                            raw_summary = display_raw_genie_response(genie_response, expand_queries=False)
                            if not assistant_summary:
                                assistant_summary = raw_summary
                    else:
                        if key_insights_output and key_insights_output.get("markdown"):
                            assistant_summary = display_key_insights_output(key_insights_output)

                        if genie_response:
                            raw_summary = display_raw_genie_response(
                                genie_response,
                                expand_queries=not bool(key_insights_output)
                            )
                            if not key_insights_output:
                                assistant_summary = raw_summary

                    if st.session_state.use_key_insights_task and not key_insights_output and not genie_response:
                        st.info("No formatted insights were produced for this query. Try disabling the 3-node Key Insights task or rephrasing the question.")

                    # Display memory statistics in expander
                    if st.session_state.executor and st.session_state.executor.memory:
                        with st.expander("💾 Memory State", expanded=False):
                            display_memory_stats(st.session_state.executor)

                    # Add to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": assistant_summary,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "date": datetime.now().date().isoformat(),
                        "data": result
                    })

                    # Reset execution state for next query
                    st.session_state.executing = False
                    st.session_state.execution_steps = []
                    st.session_state.execution_complete = False
                    st.session_state.execution_result = None
                    st.session_state.current_step_index = 0
                    st.session_state.pending_execution = None  # Clear pending execution

                    # Rerun to show the complete conversation
                    st.rerun()
                else:
                    if st.session_state.execution_complete:
                        st.error("✗ LangGraph execution failed")
                        # Reset execution state
                        st.session_state.executing = False
                        st.session_state.execution_steps = []
                        st.session_state.execution_complete = False
                        st.session_state.execution_result = None
                        st.session_state.current_step_index = 0
                        st.session_state.pending_execution = None  # Clear pending execution
    else:
        st.info("💡 Tip: Enable LangGraph mode in the sidebar to see the 7-step reasoning pipeline and memory system in action!")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #9aa4b2; padding: 20px;">
    <small>🧠 Powered by Databricks Genie API + LangGraph Memory System | 🔬 Show Reasoning Nodes</small>
</div>
""", unsafe_allow_html=True)
