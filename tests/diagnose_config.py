"""
Comprehensive diagnostics for Databricks configuration
Run this to verify your setup is correct
"""
import os
import sys
from pathlib import Path

print("="*70)
print("CONFIGURATION DIAGNOSTICS")
print("="*70)

# Step 1: Check .env file
print("\n1. Checking .env file...")
env_path = Path(__file__).parent / ".env"
print(f"   Looking for: {env_path}")
print(f"   Exists: {env_path.exists()}")

if env_path.exists():
    print(f"   Size: {env_path.stat().st_size} bytes")
    print(f"   Readable: {os.access(env_path, os.R_OK)}")
else:
    print("   ❌ .env file not found!")
    sys.exit(1)

# Step 2: Load .env
print("\n2. Loading .env file...")
from dotenv import load_dotenv
result = load_dotenv(dotenv_path=env_path, override=True)
print(f"   load_dotenv() returned: {result}")

# Step 3: Check environment variables
print("\n3. Environment variables after .env load:")
env_vars = {
    "DATABRICKS_PROFILE": os.getenv("DATABRICKS_PROFILE"),
    "GENIE_SPACE_ID": os.getenv("GENIE_SPACE_ID"),
    "LLM_MODEL_NAME": os.getenv("LLM_MODEL_NAME"),
}

for key, value in env_vars.items():
    if value:
        # Mask sensitive values
        display_value = value if key in ["DATABRICKS_PROFILE", "LLM_MODEL_NAME"] else f"{value[:8]}..." if len(value) > 8 else value
        print(f"   ✓ {key}={display_value}")
    else:
        print(f"   ✗ {key}=NOT SET")

# Step 4: Load Databricks config
print("\n4. Loading Databricks configuration...")
try:
    from utils import read_databricks_config, get_env_variable, get_genie_space_id

    profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
    print(f"   Profile: {profile}")

    workspace_url, api_token = read_databricks_config(profile)
    print(f"   Workspace URL: {workspace_url}")
    print(f"   API Token: {'*' * 20} (configured)")

    space_id = get_genie_space_id()
    print(f"   Space ID: {space_id}")

    # Check workspace name
    workspace_name = workspace_url.split('.')[-3] if workspace_url else "unknown"
    print(f"\n   📍 Workspace: {workspace_name}")

    expected = os.getenv("EXPECTED_WORKSPACE")
    if not expected:
        print("   ℹ️  Set EXPECTED_WORKSPACE to verify the workspace name")
    elif workspace_name == expected:
        print(f"   ✅ Using expected workspace ({workspace_name})")
    else:
        print(f"   ❌ Using workspace {workspace_name}, expected {expected}")
        print("   💡 Check DATABRICKS_PROFILE in your .env")

except Exception as e:
    print(f"   ❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("DIAGNOSIS COMPLETE")
print("="*70)
