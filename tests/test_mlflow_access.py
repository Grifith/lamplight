"""
Test script to verify access to MLflow endpoint in your Databricks workspace.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)

try:
    from openai import OpenAI
    from utils import read_databricks_config, get_env_variable
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please install required packages: pip install openai python-dotenv")
    sys.exit(1)

def test_mlflow_endpoint():
    """Test connection and access to the MLflow endpoint."""

    print("🔍 Testing MLflow endpoint access...")
    print("=" * 70)

    # Get configuration
    try:
        profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
        workspace_url, api_token = read_databricks_config(profile)
        model_name = get_env_variable("LLM_MODEL_NAME", required=True)

        print(f"✓ Profile: {profile}")
        print(f"✓ Workspace: {workspace_url}")
        print(f"✓ Model endpoint: {model_name}")
        print("=" * 70)

    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

    # Test endpoint access
    try:
        print("\n🔄 Testing endpoint connection...")

        client = OpenAI(
            api_key=api_token,
            base_url=f"{workspace_url}/serving-endpoints"
        )

        # Make a simple test call
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant."
                },
                {
                    "role": "user",
                    "content": "Say 'Hello, MLflow endpoint is working!' in one sentence."
                }
            ],
            max_tokens=50,
            temperature=0.0
        )

        result = response.choices[0].message.content
        print(f"✅ SUCCESS! Endpoint is accessible.")
        print(f"\nResponse from {model_name}:")
        print(f"  {result}")
        print("=" * 70)

        return True

    except Exception as e:
        print(f"❌ FAILED: {e}")
        print(f"\nError details: {type(e).__name__}")
        print("=" * 70)

        if "404" in str(e) or "not found" in str(e).lower():
            print("\n💡 Possible issues:")
            print("  - Model endpoint name is incorrect")
            print("  - Endpoint doesn't exist in this workspace")
            print("  - Check your LLM_MODEL_NAME in .env file")
        elif "401" in str(e) or "403" in str(e) or "unauthorized" in str(e).lower():
            print("\n💡 Possible issues:")
            print("  - API token is invalid or expired")
            print("  - You don't have permission to access this endpoint")
            print("  - Check your Databricks profile credentials")
        else:
            print("\n💡 Possible issues:")
            print("  - Network connectivity issue")
            print("  - Endpoint is not running or unavailable")

        return False

if __name__ == "__main__":
    success = test_mlflow_endpoint()
    sys.exit(0 if success else 1)
