"""
Databricks Genie API Client
Single source of truth for all Genie Space API interactions.
Used by both main.py (CLI) and genie_graph.py (LangGraph pipeline).
"""

import time
import logging
import requests
from typing import Optional

logger = logging.getLogger(__name__)


def get_conversation_message(
    workspace_url: str,
    api_token: str,
    space_id: str,
    conversation_id: str,
    message_id: str,
) -> dict:
    """Retrieve a specific message from a Genie conversation."""
    endpoint = (
        f"{workspace_url}/api/2.0/genie/spaces/{space_id}"
        f"/conversations/{conversation_id}/messages/{message_id}"
    )
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    response = requests.get(endpoint, headers=headers, timeout=30)
    response.raise_for_status()
    return response.json()


def poll_message_result(
    workspace_url: str,
    api_token: str,
    space_id: str,
    conversation_id: str,
    message_id: str,
    max_retries: int = 30,
    retry_interval: int = 2,
) -> dict:
    """
    Poll until Genie message is COMPLETED/FAILED or max_retries exhausted.

    Returns the final message dict (may have status 'timeout' on exhaustion).
    """
    start_time = time.time()

    for attempt in range(max_retries):
        try:
            result = get_conversation_message(
                workspace_url, api_token, space_id, conversation_id, message_id
            )
            status = result.get("status", "unknown").upper()
            elapsed = int(time.time() - start_time)
            logger.debug(f"[{elapsed}s] Attempt {attempt + 1}/{max_retries} → {status}")

            if status in ("COMPLETED", "COMPLETE"):
                return result
            if status in ("FAILED", "ERROR"):
                return result

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                logger.debug(f"Message not found yet (attempt {attempt + 1}) — retrying")
            else:
                raise
        except Exception as e:
            logger.warning(f"Polling attempt {attempt + 1} failed: {e}")

        time.sleep(retry_interval)

    logger.warning(f"Max retries ({max_retries}) reached for message {message_id}")
    try:
        return get_conversation_message(
            workspace_url, api_token, space_id, conversation_id, message_id
        )
    except Exception:
        return {"status": "timeout", "message_id": message_id, "error": "Max retries exceeded"}


def start_conversation(
    workspace_url: str,
    api_token: str,
    space_id: str,
    message: str,
    conversation_id: Optional[str] = None,
    max_retries: int = 30,
    retry_interval: int = 2,
) -> dict:
    """
    Start a new Genie conversation or continue an existing one, then poll for
    the completed result.

    Returns the final polled message dict with 'conversation_id' and
    'message_id' guaranteed to be present.
    """
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }

    use_existing = bool(conversation_id and conversation_id not in ("unknown", "None"))

    if use_existing:
        endpoint = (
            f"{workspace_url}/api/2.0/genie/spaces/{space_id}"
            f"/conversations/{conversation_id}/messages"
        )
        payload = {"content": message}
    else:
        endpoint = f"{workspace_url}/api/2.0/genie/spaces/{space_id}/start-conversation"
        payload = {"title": message[:100], "content": message}

    response = requests.post(endpoint, json=payload, headers=headers, timeout=30)
    response.raise_for_status()
    initial = response.json()

    msg_id = initial.get("message_id")
    conv_id = initial.get("conversation_id") or conversation_id

    if not msg_id or not conv_id:
        return initial

    result = poll_message_result(
        workspace_url, api_token, space_id, conv_id, msg_id,
        max_retries=max_retries, retry_interval=retry_interval,
    )
    result.setdefault("message_id", msg_id)
    result.setdefault("conversation_id", conv_id)
    return result

