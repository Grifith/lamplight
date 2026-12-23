"""
Log Viewer Component for Streamlit
Displays recent logs and queries in the UI.
"""

import json
import streamlit as st
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime


def get_recent_logs(logs_dir: str = "logs", limit: int = 10) -> List[Dict[str, Any]]:
    """Get the most recent log entries."""
    logs_path = Path(logs_dir)

    if not logs_path.exists():
        return []

    all_logs = []

    # Read from reasoning logs (JSONL format)
    reasoning_dir = logs_path / "reasoning"
    if reasoning_dir.exists():
        for log_file in reasoning_dir.glob("reasoning_*.jsonl"):
            try:
                with open(log_file, 'r') as f:
                    for line in f:
                        if line.strip():
                            log_entry = json.loads(line)
                            log_entry["source"] = "reasoning"
                            all_logs.append(log_entry)
            except Exception:
                pass

    # Sort by timestamp and return most recent
    all_logs.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    return all_logs[:limit]


def get_recent_queries(logs_dir: str = "logs", limit: int = 5) -> List[Dict[str, Any]]:
    """Get the most recent SQL queries."""
    logs_path = Path(logs_dir)
    queries_dir = logs_path / "queries"

    if not queries_dir.exists():
        return []

    queries = []

    # Read SQL files
    for sql_file in sorted(queries_dir.glob("query_*.sql"), reverse=True)[:limit]:
        try:
            with open(sql_file, 'r') as f:
                content = f.read()

                # Extract metadata from comments
                metadata = {}
                sql_lines = []
                for line in content.split('\n'):
                    if line.startswith('--'):
                        if ':' in line:
                            key, value = line[2:].split(':', 1)
                            metadata[key.strip()] = value.strip()
                    else:
                        sql_lines.append(line)

                queries.append({
                    "file": sql_file.name,
                    "metadata": metadata,
                    "query": '\n'.join(sql_lines).strip()
                })
        except Exception:
            pass

    return queries


def get_recent_llm_calls(logs_dir: str = "logs", limit: int = 3) -> List[Dict[str, Any]]:
    """Get the most recent LLM calls."""
    logs_path = Path(logs_dir)
    llm_dir = logs_path / "llm_calls"

    if not llm_dir.exists():
        return []

    llm_calls = []

    # Read JSON files
    for json_file in sorted(llm_dir.glob("llm_*.json"), reverse=True)[:limit]:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                llm_calls.append(data)
        except Exception:
            pass

    return llm_calls


def display_logs_sidebar():
    """Display logs in the Streamlit sidebar."""
    st.sidebar.divider()
    st.sidebar.subheader("📋 Recent Logs")

    # Recent queries
    with st.sidebar.expander("🗄️ Recent SQL Queries", expanded=False):
        queries = get_recent_queries(limit=3)
        if queries:
            for i, query_info in enumerate(queries, 1):
                st.caption(f"**Query {i}**")
                timestamp = query_info["metadata"].get("Timestamp", "N/A")
                statement_id = query_info["metadata"].get("Statement ID", "N/A")
                st.caption(f"Time: {timestamp[:19] if len(timestamp) > 19 else timestamp}")
                st.caption(f"ID: `{statement_id[:8]}...`" if len(statement_id) > 8 else f"ID: `{statement_id}`")
                with st.container():
                    st.code(query_info["query"][:200] + "..." if len(query_info["query"]) > 200 else query_info["query"], language="sql")
                st.divider()
        else:
            st.info("No queries logged yet")

    # Recent LLM calls
    with st.sidebar.expander("🤖 Recent LLM Calls", expanded=False):
        llm_calls = get_recent_llm_calls(limit=3)
        if llm_calls:
            for i, call in enumerate(llm_calls, 1):
                st.caption(f"**Call {i}**")
                st.caption(f"Model: {call.get('model', 'N/A')}")
                st.caption(f"Purpose: {call.get('purpose', 'N/A')}")
                timestamp = call.get("timestamp", "N/A")
                st.caption(f"Time: {timestamp[:19] if len(timestamp) > 19 else timestamp}")
                st.caption(f"Prompt: {call.get('prompt_length', 0)} chars")
                st.caption(f"Response: {call.get('response_length', 0)} chars")
                st.divider()
        else:
            st.info("No LLM calls logged yet")

    # Recent reasoning steps
    with st.sidebar.expander("🧠 Recent Reasoning Steps", expanded=False):
        logs = get_recent_logs(limit=5)
        if logs:
            for log in logs:
                step_name = log.get("step_name", "Unknown")
                status = log.get("status", "Unknown")
                timestamp = log.get("timestamp", "N/A")

                status_emoji = {
                    "SUCCESS": "✅",
                    "ERROR": "❌",
                    "SKIPPED": "⏭️",
                    "FAILED": "❌"
                }.get(status, "❓")

                st.caption(f"{status_emoji} {step_name}")
                st.caption(f"Time: {timestamp[:19] if len(timestamp) > 19 else timestamp}")
                st.divider()
        else:
            st.info("No reasoning steps logged yet")


def display_log_files_info(logs_dir: str = "logs"):
    """Display information about log files."""
    logs_path = Path(logs_dir)

    if not logs_path.exists():
        st.info(f"Logs directory does not exist: {logs_dir}")
        return

    st.markdown("### 📁 Log Files Location")
    st.code(str(logs_path.absolute()))

    # Count files in each subdirectory
    subdirs = ["queries", "llm_calls", "routing", "genie_calls", "reasoning"]
    file_counts = {}

    for subdir in subdirs:
        subdir_path = logs_path / subdir
        if subdir_path.exists():
            file_counts[subdir] = len(list(subdir_path.glob("*")))
        else:
            file_counts[subdir] = 0

    # Display file counts
    st.markdown("### 📊 Log File Counts")
    cols = st.columns(len(subdirs))
    for i, subdir in enumerate(subdirs):
        with cols[i]:
            st.metric(subdir.replace("_", " ").title(), file_counts[subdir])

    # Show main execution logs
    main_logs = list(logs_path.glob("execution_*.log"))
    if main_logs:
        st.markdown(f"### 📝 Execution Logs ({len(main_logs)} files)")
        for log_file in sorted(main_logs, reverse=True)[:3]:
            st.caption(f"- {log_file.name}")


def show_full_log_viewer():
    """Show a full log viewer page (can be called from a separate page)."""
    st.title("📋 Full Log Viewer")

    tabs = st.tabs(["SQL Queries", "LLM Calls", "Reasoning Steps", "File Info"])

    with tabs[0]:
        st.subheader("🗄️ All SQL Queries")
        queries = get_recent_queries(limit=20)
        if queries:
            for i, query_info in enumerate(queries, 1):
                with st.expander(f"Query {i} - {query_info['metadata'].get('Statement ID', 'N/A')[:8]}...", expanded=False):
                    for key, value in query_info["metadata"].items():
                        st.caption(f"**{key}:** {value}")
                    st.code(query_info["query"], language="sql")
        else:
            st.info("No queries logged yet")

    with tabs[1]:
        st.subheader("🤖 All LLM Calls")
        llm_calls = get_recent_llm_calls(limit=20)
        if llm_calls:
            for i, call in enumerate(llm_calls, 1):
                with st.expander(f"LLM Call {i} - {call.get('purpose', 'N/A')}", expanded=False):
                    st.caption(f"**Model:** {call.get('model')}")
                    st.caption(f"**Timestamp:** {call.get('timestamp')}")
                    st.caption(f"**Purpose:** {call.get('purpose')}")

                    with st.expander("View Prompt", expanded=False):
                        st.text_area("Prompt", call.get("prompt", ""), height=200, disabled=True)

                    with st.expander("View Response", expanded=False):
                        st.text_area("Response", call.get("response", ""), height=200, disabled=True)
        else:
            st.info("No LLM calls logged yet")

    with tabs[2]:
        st.subheader("🧠 All Reasoning Steps")
        logs = get_recent_logs(limit=50)
        if logs:
            for log in logs:
                step_name = log.get("step_name", "Unknown")
                status = log.get("status", "Unknown")
                timestamp = log.get("timestamp", "N/A")

                status_emoji = {
                    "SUCCESS": "✅",
                    "ERROR": "❌",
                    "SKIPPED": "⏭️",
                    "FAILED": "❌"
                }.get(status, "❓")

                with st.expander(f"{status_emoji} {step_name} - {timestamp[:19]}", expanded=False):
                    st.json(log)
        else:
            st.info("No reasoning steps logged yet")

    with tabs[3]:
        display_log_files_info()
