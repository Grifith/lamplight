"""
Diagnostic script to identify why the reasoning agent is not returning results.
"""

import os
import sys
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import read_databricks_config, get_env_variable, get_genie_space_id
from planner.reasoning_agent import ReasoningAgent
from planner.space_registry import SpaceRegistry

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def diagnose_configuration():
    """Check if all required configuration is present."""
    print("\n" + "="*70)
    print("CONFIGURATION DIAGNOSIS")
    print("="*70)

    issues = []
    warnings = []

    # Check environment variables
    print("\n1. Environment Variables:")
    profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
    print(f"   ✓ DATABRICKS_PROFILE: {profile}")

    llm_model = get_env_variable("LLM_MODEL_NAME", default="")
    if llm_model:
        print(f"   ✓ LLM_MODEL_NAME: {llm_model}")
    else:
        issues.append("LLM_MODEL_NAME is not set")
        print(f"   ✗ LLM_MODEL_NAME: NOT SET")

    # Check Databricks config
    print("\n2. Databricks Configuration:")
    try:
        workspace_url, api_token = read_databricks_config(profile)
        print(f"   ✓ Workspace URL: {workspace_url}")
        print(f"   ✓ API Token: {'*' * 20}")
    except Exception as e:
        issues.append(f"Failed to read Databricks config: {e}")
        print(f"   ✗ Error: {e}")
        return issues, warnings

    # Check Genie space ID
    print("\n3. Genie Space ID:")
    try:
        space_id = get_genie_space_id()
        if space_id:
            print(f"   ✓ Space ID: {space_id}")
        else:
            warnings.append("GENIE_SPACE_ID not set (OK if using router)")
            print(f"   ⚠ Space ID: NOT SET (OK if using router)")
    except Exception as e:
        warnings.append(f"Could not get space ID: {e}")
        print(f"   ⚠ Error: {e}")

    # Check space registry
    print("\n4. Space Registry:")
    try:
        registry = SpaceRegistry()
        enabled_spaces = registry.list_enabled_spaces()
        if enabled_spaces:
            print(f"   ✓ Enabled spaces: {len(enabled_spaces)}")
            for space in enabled_spaces:
                print(f"      - {space.name} ({space.space_id[:8]}...)")
        else:
            warnings.append("No enabled spaces in registry (router will not work)")
            print(f"   ⚠ No enabled spaces found")
    except Exception as e:
        warnings.append(f"Space registry error: {e}")
        print(f"   ⚠ Registry error: {e}")

    return issues, warnings, workspace_url, api_token, space_id, llm_model


def test_reasoning_agent(workspace_url, api_token, space_id, llm_model):
    """Test the reasoning agent with a simple query."""
    print("\n" + "="*70)
    print("REASONING AGENT TEST")
    print("="*70)

    if not llm_model:
        print("\n✗ Cannot test: LLM_MODEL_NAME not configured")
        return False

    print("\n1. Initializing ReasoningAgent...")
    try:
        agent = ReasoningAgent(
            workspace_url=workspace_url,
            api_token=api_token,
            space_id=space_id,
            model_name=llm_model,
            use_router=False,
            max_total_queries=2,  # Limit for test
        )
        print("   ✓ Agent initialized successfully")
    except Exception as e:
        print(f"   ✗ Initialization failed: {e}")
        logger.exception("Agent initialization failed")
        return False

    print("\n2. Testing with simple query...")
    test_query = "What is the total count of records?"

    try:
        print(f"   Query: '{test_query}'")
        print("\n   Streaming results:")

        event_count = 0
        for event in agent.execute(test_query):
            event_count += 1
            event_type = type(event).__name__
            print(f"      [{event_count}] {event_type}: ", end="")

            if hasattr(event, 'type'):
                print(f"type={event.type}", end="")
                if hasattr(event, 'title'):
                    print(f", title={event.title}", end="")
                if hasattr(event, 'message'):
                    print(f", message={event.message[:50]}..." if len(event.message) > 50 else f", message={event.message}", end="")
            elif hasattr(event, 'content'):
                content_preview = event.content[:100] + "..." if len(event.content) > 100 else event.content
                print(f"content={content_preview}", end="")
            print()

        if event_count == 0:
            print("\n   ✗ No events returned from agent!")
            return False
        else:
            print(f"\n   ✓ Agent returned {event_count} events")
            return True

    except Exception as e:
        print(f"\n   ✗ Execution failed: {e}")
        logger.exception("Agent execution failed")
        return False


def main():
    """Run full diagnostics."""
    print("\n🔍 REASONING AGENT DIAGNOSTICS")
    print("=" * 70)

    # Check configuration
    issues, warnings, workspace_url, api_token, space_id, llm_model = diagnose_configuration()

    # Print summary
    print("\n" + "="*70)
    print("CONFIGURATION SUMMARY")
    print("="*70)

    if issues:
        print("\n❌ CRITICAL ISSUES:")
        for issue in issues:
            print(f"   - {issue}")

    if warnings:
        print("\n⚠️  WARNINGS:")
        for warning in warnings:
            print(f"   - {warning}")

    if not issues:
        print("\n✓ All critical configuration checks passed")

    # Test agent if configuration is OK
    if not issues and llm_model:
        print("\n" + "="*70)
        success = test_reasoning_agent(workspace_url, api_token, space_id, llm_model)

        if success:
            print("\n" + "="*70)
            print("✅ DIAGNOSIS COMPLETE: Reasoning agent is working")
            print("="*70)
        else:
            print("\n" + "="*70)
            print("❌ DIAGNOSIS COMPLETE: Reasoning agent failed test")
            print("="*70)
    else:
        print("\n" + "="*70)
        print("⚠️  Cannot test agent due to configuration issues")
        print("="*70)

    print("\n💡 RECOMMENDATIONS:")
    if not llm_model:
        print("   1. Set LLM_MODEL_NAME in your .env file")
        print("      Example: LLM_MODEL_NAME=databricks-meta-llama-3-1-70b-instruct")
    if not space_id:
        print("   2. Set GENIE_SPACE_ID in your .env file (if not using router)")
        print("      Example: GENIE_SPACE_ID=01abc123-...")
    if warnings and "No enabled spaces" in str(warnings):
        print("   3. Configure space registry in secure/spaces_config.json")
        print("      Or disable router mode")

    print()


if __name__ == "__main__":
    main()
