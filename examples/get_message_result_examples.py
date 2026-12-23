"""
Examples: How to Get Message Results from Databricks Genie Space API
This file demonstrates different approaches to retrieve message results.
"""

import requests
import json
from typing import Optional
import time
import os
from utils import read_databricks_config


# ============================================================================
# APPROACH 1: Simple GET Request (One-shot)
# ============================================================================

def get_message_result_simple(
    workspace_url: str,
    api_token: str,
    space_id: str,
    conversation_id: str,
    message_id: str
) -> dict:
    """
    Simple one-shot GET request to retrieve a message result.
    Use this if you know the message is already complete.

    Endpoint: GET /api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}/messages/{message_id}
    """
    endpoint = f"{workspace_url}/api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}/messages/{message_id}"

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    response = requests.get(endpoint, headers=headers, timeout=30)
    response.raise_for_status()
    return response.json()


# ============================================================================
# APPROACH 2: Polling with Timeout (Recommended)
# ============================================================================

def get_message_result_with_polling(
    workspace_url: str,
    api_token: str,
    space_id: str,
    conversation_id: str,
    message_id: str,
    max_wait_seconds: int = 60,
    poll_interval: int = 2
) -> dict:
    """
    Retrieve message result with polling until complete.
    This is the RECOMMENDED approach for production use.

    Steps:
    1. GET the message status
    2. Check if status == "complete"
    3. If not complete, wait and retry
    4. Continue until complete or timeout

    Args:
        max_wait_seconds: Total seconds to wait (e.g., 60 seconds)
        poll_interval: Seconds between polls (e.g., 2 seconds)

    Returns:
        Complete message result when status is "complete"
    """
    endpoint = f"{workspace_url}/api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}/messages/{message_id}"

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    start_time = time.time()
    attempt = 0

    while time.time() - start_time < max_wait_seconds:
        attempt += 1

        try:
            # GET the message
            response = requests.get(endpoint, headers=headers, timeout=30)
            response.raise_for_status()
            message = response.json()

            status = message.get("status", "unknown")
            elapsed = int(time.time() - start_time)

            print(f"[{elapsed}s] Attempt {attempt}: Status = {status}")

            # Check if processing is complete
            if status == "complete":
                print("✓ Message processing complete!")
                return message

            elif status == "error":
                print("✗ Message processing failed!")
                return message

            # Still processing, wait and retry
            print(f"   Waiting {poll_interval}s before next poll...")
            time.sleep(poll_interval)

        except Exception as e:
            print(f"Error: {e}")
            time.sleep(poll_interval)

    # Timeout - return last state
    print(f"✗ Timeout: Message still processing after {max_wait_seconds}s")
    try:
        response = requests.get(endpoint, headers=headers, timeout=30)
        return response.json()
    except Exception:
        return {"status": "timeout", "message_id": message_id}


# ============================================================================
# APPROACH 3: Async/Callback Pattern (For Applications)
# ============================================================================

class GenieMessagePoller:
    """
    Class-based poller for managing message result retrieval.
    Useful when integrating with applications.
    """

    def __init__(self, workspace_url: str, api_token: str, space_id: str):
        self.workspace_url = workspace_url
        self.api_token = api_token
        self.space_id = space_id
        self.headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json"
        }

    def get_result(
        self,
        conversation_id: str,
        message_id: str,
        max_wait_seconds: int = 60,
        poll_interval: int = 2
    ) -> Optional[dict]:
        """
        Poll for message result.
        Returns the result when complete, or None if timeout.
        """
        endpoint = f"{self.workspace_url}/api/2.0/genie/spaces/{self.space_id}/conversations/{conversation_id}/messages/{message_id}"

        start_time = time.time()

        while time.time() - start_time < max_wait_seconds:
            try:
                response = requests.get(endpoint, headers=self.headers, timeout=30)
                response.raise_for_status()
                message = response.json()

                if message.get("status") == "complete":
                    return message
                elif message.get("status") == "error":
                    return message

                time.sleep(poll_interval)

            except Exception as e:
                print(f"Error: {e}")
                time.sleep(poll_interval)

        return None


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

def example_usage():
    """
    Complete example showing how to get message results.

    Required environment variables:
    - GENIE_SPACE_ID: Your Genie Space ID
    - CONVERSATION_ID: From a previous conversation (as argument or env var)
    - MESSAGE_ID: From a previous message (as argument or env var)
    """

    # Read configuration from environment and config file
    try:
        WORKSPACE_URL, API_TOKEN = read_databricks_config()
        SPACE_ID = os.getenv("GENIE_SPACE_ID")

        if not SPACE_ID:
            print("✗ Error: GENIE_SPACE_ID environment variable is not set")
            print("Please set it: export GENIE_SPACE_ID='your-space-id'")
            return

        # Get conversation and message IDs from environment or use placeholders
        CONVERSATION_ID = os.getenv("CONVERSATION_ID", "your-conversation-id")
        MESSAGE_ID = os.getenv("MESSAGE_ID", "your-message-id")

    except Exception as e:
        print(f"✗ Error reading configuration: {e}")
        return

    # If using placeholder values, show error
    if CONVERSATION_ID == "your-conversation-id" or MESSAGE_ID == "your-message-id":
        print("⚠️  ERROR: CONVERSATION_ID and MESSAGE_ID are required")
        print("    1. Run main.py to start a conversation")
        print("    2. Set environment variables:")
        print("       export CONVERSATION_ID='your-conversation-id'")
        print("       export MESSAGE_ID='your-message-id'")
        return

    print("=" * 80)
    print("EXAMPLE 1: Simple One-Shot GET (if you know message is complete)")
    print("=" * 80)
    try:
        result = get_message_result_simple(
            workspace_url=WORKSPACE_URL,
            api_token=API_TOKEN,
            space_id=SPACE_ID,
            conversation_id=CONVERSATION_ID,
            message_id=MESSAGE_ID
        )
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"Error: {e}")


    print("\n" + "=" * 80)
    print("EXAMPLE 2: With Polling (RECOMMENDED for production)")
    print("=" * 80)
    try:
        result = get_message_result_with_polling(
            workspace_url=WORKSPACE_URL,
            api_token=API_TOKEN,
            space_id=SPACE_ID,
            conversation_id=CONVERSATION_ID,
            message_id=MESSAGE_ID,
            max_wait_seconds=60,  # Wait up to 60 seconds
            poll_interval=2        # Check every 2 seconds
        )
        print("\nFinal Result:")
        print(json.dumps(result, indent=2))

        # Extract the content/response
        if "content" in result:
            print("\n--- GENIE RESPONSE ---")
            print(result["content"])
    except Exception as e:
        print(f"Error: {e}")

    print("\n" + "=" * 80)
    print("EXAMPLE 3: Using Class-Based Poller")
    print("=" * 80)
    try:
        poller = GenieMessagePoller(
            workspace_url=WORKSPACE_URL,
            api_token=API_TOKEN,
            space_id=SPACE_ID
        )

        result = poller.get_result(
            conversation_id=CONVERSATION_ID,
            message_id=MESSAGE_ID,
            max_wait_seconds=60
        )

        if result:
            print("Result received:")
            print(json.dumps(result, indent=2))
        else:
            print("Timeout waiting for result")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    example_usage()

