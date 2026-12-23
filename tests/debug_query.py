"""
Debug script to test fetching a specific statement result from Databricks
"""
import requests
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from utils import read_databricks_config, get_env_variable

# Load .env file first
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)
    print(f"✅ Loaded .env file from: {env_path}")
else:
    print(f"⚠️ .env file not found at: {env_path}")

# Get configuration from environment variable
profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
workspace_url, api_token = read_databricks_config(profile)

print(f"Using profile: {profile}")
print(f"Workspace: {workspace_url}")
print()

# Use a recent statement ID from logs
statement_id = "01f14ea1-451c-1c1e-b5fc-7af23ac0b92d"

headers = {
    "Authorization": f"Bearer {api_token}",
    "Content-Type": "application/json"
}

statement_url = f"{workspace_url}/api/2.0/sql/statements/{statement_id}"

print(f"Fetching statement: {statement_id}")
print(f"URL: {statement_url}")
print()

try:
    resp = requests.get(statement_url, headers=headers, timeout=30)

    print(f"Status code: {resp.status_code}")
    print(f"Response text: {resp.text[:500]}")

    resp.raise_for_status()
    payload = resp.json()

    print("Response received:")
    print(json.dumps(payload, indent=2))

    status = payload.get("status", {})
    print(f"\n\nStatus: {status.get('state', 'unknown')}")

    if "error" in status:
        print(f"Error: {status['error']}")

    result = payload.get("result", {})
    print(f"\nResult keys: {list(result.keys())}")

    data = result.get("data_array") or result.get("data")
    print(f"Data: {data}")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
