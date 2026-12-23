"""
Check the actual result data from a statement ID
"""
import sys
import requests
import json
from utils import read_databricks_config, get_env_variable

if len(sys.argv) < 2:
    print("Usage: python check_query_result.py <statement_id>")
    sys.exit(1)

statement_id = sys.argv[1]

# Load config
profile = get_env_variable("DATABRICKS_PROFILE", "DEFAULT")
workspace_url, api_token = read_databricks_config(profile)

headers = {
    "Authorization": f"Bearer {api_token}",
    "Content-Type": "application/json"
}

# Fetch statement
url = f"{workspace_url}/api/2.0/sql/statements/{statement_id}"
print(f"Fetching: {url}")

try:
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    print("\n" + "="*70)
    print("STATEMENT RESULT")
    print("="*70)

    status = data.get("status", {})
    print(f"\nStatus: {status.get('state')}")

    result = data.get("result", {})
    print(f"Result keys: {list(result.keys())}")

    # Check for data
    data_array = result.get("data_array", [])
    print(f"\nData array length: {len(data_array)}")

    if data_array:
        print(f"\nFirst few rows:")
        for i, row in enumerate(data_array[:5]):
            print(f"  Row {i}: {row}")
    else:
        print("\n⚠️ No data_array found or it's empty")

    # Check schema
    schema = result.get("schema", {})
    if schema:
        columns = schema.get("columns", [])
        print(f"\nSchema columns: {len(columns)}")
        for col in columns:
            print(f"  - {col.get('name')} ({col.get('type_text')})")

    # Check manifest
    manifest = data.get("manifest", {})
    if manifest:
        print(f"\nManifest keys: {list(manifest.keys())}")

    # Raw JSON for debugging
    print("\n" + "="*70)
    print("RAW RESULT SECTION")
    print("="*70)
    print(json.dumps(result, indent=2)[:1000])

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()