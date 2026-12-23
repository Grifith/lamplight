"""
Entry point for the full Genie + LangGraph + Streamlit stack.

Modes:
  --mode streamlit  (default) – launches streamlit_app_langgraph.py
  --mode cli        – sends a single query directly to the Genie API

Genie API calls are delegated to genie_client.py (shared with genie_graph.py).
"""

import json
import argparse
import logging
import subprocess
from pathlib import Path
from dotenv import load_dotenv

from utils import read_databricks_config, get_env_variable, get_genie_space_id
import genie_client

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_env() -> None:
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)


def _load_config() -> tuple[str, str, str, str]:
    profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
    workspace_url, api_token = read_databricks_config(profile)
    space_id = get_genie_space_id()
    return profile, workspace_url, api_token, space_id


def run_cli(message: str, max_retries: int, retry_interval: int) -> int:
    try:
        profile, workspace_url, api_token, space_id = _load_config()
        logger.info(f"Profile: {profile} | Workspace: {workspace_url} | Space: {space_id}")
    except Exception as e:
        logger.error(f"Configuration error: {e}")
        return 1

    result = genie_client.start_conversation(
        workspace_url=workspace_url,
        api_token=api_token,
        space_id=space_id,
        message=message,
        max_retries=max_retries,
        retry_interval=retry_interval,
    )

    status = (result.get("status") or "unknown").upper()
    logger.info(f"Final status: {status}")
    print(json.dumps(result, indent=2))
    return 0 if status in ("COMPLETED", "COMPLETE") else 1


def run_streamlit(port: int) -> int:
    app_path = Path(__file__).parent / "streamlit_app_langgraph.py"
    if not app_path.exists():
        logger.error(f"Streamlit app not found: {app_path}")
        return 1
    logger.info(f"Starting Streamlit on port {port}")
    return subprocess.call(["streamlit", "run", str(app_path), "--server.port", str(port)])


def main():
    _load_env()
    parser = argparse.ArgumentParser(description="E2E Genie + LangGraph + Streamlit runner")
    parser.add_argument("--mode", choices=["cli", "streamlit"], default="streamlit")
    parser.add_argument("--message", default="What is the distribution of consumers by segment?")
    parser.add_argument("--max-retries", type=int, default=30)
    parser.add_argument("--retry-interval", type=int, default=2)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    if args.mode == "streamlit":
        raise SystemExit(run_streamlit(args.port))
    raise SystemExit(run_cli(args.message, args.max_retries, args.retry_interval))


if __name__ == "__main__":
    main()
