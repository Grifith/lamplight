"""
Simple Polling Example for Databricks Genie Space API
======================================================

This script shows the minimal code needed to:
1. Start a conversation session (stateful)
2. Send a message to that conversation
3. Poll for the response status
4. Display the result when complete
"""

import requests
import json
import time
import os
from typing import Optional
from utils import read_databricks_config, get_env_variable, get_genie_space_id


def send_message_and_poll(
    workspace_url: str,
    api_token: str,
    space_id: str,
    message: str,
    max_wait_seconds: int = 60
):
    """
    Send a message to Genie and poll until response is complete.

    Args:
        workspace_url: Your Databricks workspace URL
        api_token: Your Databricks API token
        space_id: The Genie space ID
        message: Your question/prompt
        max_wait_seconds: Maximum time to wait for response

    Returns:
        The completed message response or None if timeout
    """

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    print(f"📤 Sending message: '{message}'")
    print("-" * 80)

    # STEP 1: Start a new conversation with the message
    # Note: start-conversation requires BOTH 'title' and 'content' fields
    # This creates the conversation AND sends the first message in one request
    start_endpoint = f"{workspace_url}/api/2.0/genie/spaces/{space_id}/start-conversation"

    try:
        print("Sending message to Genie...")
        payload = {
            "title": message[:100],  # Use first 100 chars as title
            "content": message        # The actual message
        }
        response = requests.post(start_endpoint, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        result = response.json()

        conversation_id = result.get("conversation_id")
        message_id = result.get("message_id")

        if not conversation_id or not message_id:
            print("✗ Missing conversation_id or message_id in response!")
            print(f"Response: {result}")
            return None

        print(f"✓ Message sent!")
        print(f"  Conversation ID: {conversation_id}")
        print(f"  Message ID: {message_id}")
        print()

    except requests.exceptions.HTTPError as e:
        print(f"✗ Error sending message: {e.response.status_code}")
        print(f"  {e.response.text}")
        return None

    # STEP 2: Poll for completion
    get_endpoint = f"{workspace_url}/api/2.0/genie/spaces/{space_id}/conversations/{conversation_id}/messages/{message_id}"

    start_time = time.time()
    attempt = 0

    print("⏳ Waiting for Genie response...")
    print("-" * 80)

    while time.time() - start_time < max_wait_seconds:
        attempt += 1
        elapsed = int(time.time() - start_time)

        try:
            response = requests.get(get_endpoint, headers=headers, timeout=30)
            response.raise_for_status()
            message_data = response.json()

            status = message_data.get("status", "unknown")

            print(f"[{elapsed}s] Attempt {attempt}: Status = {status}")

            # Check if complete
            if status.upper() in ["COMPLETED", "COMPLETE"]:
                print()
                print("✓" * 40)
                print("✓ RESPONSE RECEIVED!")
                print("✓" * 40)
                print()

                # Extract and display the response
                content = message_data.get("content", "")
                if content:
                    print("GENIE SAYS:")
                    print("-" * 80)
                    print(content)
                    print("-" * 80)
                else:
                    print("(No text content in response)")

                # Display attachments if any
                attachments = message_data.get("attachments", [])
                if attachments:
                    print(f"\n📎 Attachments: {len(attachments)}")
                    for i, att in enumerate(attachments, 1):
                        att_type = att.get("type", "unknown")
                        print(f"  {i}. {att_type}")

                return message_data

            elif status.upper() in ["FAILED", "ERROR"]:
                print()
                print("✗ Message processing failed!")
                print(f"Response: {json.dumps(message_data, indent=2)}")
                return message_data

            # Still processing - wait and retry
            time.sleep(2)

        except Exception as e:
            print(f"[{elapsed}s] ⚠ Error: {e}")
            time.sleep(2)

    # Timeout
    print()
    print(f"⏱ Timeout: No response after {max_wait_seconds} seconds")
    return None


def main():
    """
    Example usage - reads configuration from environment variables and ~/.databrickscfg

    Required environment variables:
    - GENIE_SPACE_ID: The Genie space ID
    - LLM_MODEL_NAME: The LLM model endpoint name

    Optional environment variables:
    - DATABRICKS_PROFILE: Databricks profile name (default: DEFAULT)
    """

    # Read configuration from environment variables and Databricks config file
    try:
        profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
        WORKSPACE_URL, API_TOKEN = read_databricks_config(profile)
        SPACE_ID = get_genie_space_id()

        print(f"✓ Configuration loaded")
        print(f"  Workspace: {WORKSPACE_URL}")
        print(f"  Profile: {profile}")
        print(f"  Space ID: {SPACE_ID}")
        print()
    except Exception as e:
        print(f"✗ Error reading configuration: {e}")
        print(f"  Make sure all required environment variables are set in your .env file")
        return


    # Your question
    question = "What is the distribution of consumers by NPS segment?"

    print()
    print("=" * 80)
    print("GENIE SPACE API - SIMPLE POLLING EXAMPLE")
    print("=" * 80)
    print()

    # Send and poll
    result = send_message_and_poll(
        workspace_url=WORKSPACE_URL,
        api_token=API_TOKEN,
        space_id=SPACE_ID,
        message=question,
        max_wait_seconds=60
    )

    if result:
        print()
        print("=" * 80)
        print("FULL JSON RESPONSE:")
        print("=" * 80)
        print(json.dumps(result, indent=2))

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()

