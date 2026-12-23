"""
Test statement fetching with proper configuration
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file FIRST
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)
    print(f"✅ Loaded .env from: {env_path}")
else:
    print(f"⚠️ No .env file found")

print(f"\nEnvironment after .env load:")
print(f"  DATABRICKS_PROFILE={os.getenv('DATABRICKS_PROFILE', 'NOT SET')}")

import requests
import pandas as pd
from utils import read_databricks_config, get_env_variable

# Get config
profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
workspace_url, api_token = read_databricks_config(profile)

print(f"\nConfiguration:")
print(f"  Profile: {profile}")
print(f"  Workspace: {workspace_url}")

# Test with a recent statement ID
statement_id = "01f14ea1-451c-1c1e-b5fc-7af23ac0b92d"

headers = {
    "Authorization": f"Bearer {api_token}",
    "Content-Type": "application/json"
}

statement_url = f"{workspace_url}/api/2.0/sql/statements/{statement_id}"

print(f"\nFetching: {statement_url}")

try:
    resp = requests.get(statement_url, headers=headers, timeout=30)
    print(f"Status code: {resp.status_code}")

    if resp.status_code == 200:
        payload = resp.json()
        status = payload.get("status", {}).get("state")
        print(f"Query status: {status}")

        result = payload.get("result", {})
        print(f"Result keys: {list(result.keys())}")

        data = result.get("data_array") or result.get("data")
        print(f"Data rows: {len(data) if data else 0}")

        # Extract columns from manifest
        manifest = payload.get("manifest", {})
        schema = manifest.get("schema", {})
        columns_info = schema.get("columns", [])
        col_names = [col.get("name") for col in columns_info if col.get("name")]
        print(f"Columns: {col_names[:5]}... (showing first 5)")

        if data:
            df = pd.DataFrame(data, columns=col_names)
            print(f"\n✅ SUCCESS: DataFrame created with {len(df)} rows x {len(df.columns)} columns")
            print(f"\nFirst row:")
            print(df.iloc[0].to_dict())
        else:
            print("\n⚠️ No data returned")
    else:
        print(f"❌ Error: {resp.text[:500]}")

except Exception as e:
    print(f"❌ Exception: {e}")
    import traceback
    traceback.print_exc()
