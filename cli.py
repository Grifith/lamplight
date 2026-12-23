"""
CLI entrypoint for the reasoning agent.

Usage:
    python cli.py "Give me the summary view for recent period"
    python cli.py "Show me breakdown by category for recent period"
"""

import sys
import argparse
import logging
from pathlib import Path
from dotenv import load_dotenv

from utils import read_databricks_config, get_env_variable, get_genie_space_id
from planner.reasoning_agent import ReasoningAgent
from planner.schemas import ThinkingStep, FinalAnswer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def print_thinking_trace():
    """Print the 'Thinking…' header."""
    print("\n" + "="*70)
    print("🧠 Thinking…")
    print("="*70)


def print_thinking_step(step: ThinkingStep):
    """Print a single thinking step."""
    if step.type == "query":
        print(f"  ✓ {step.title}")
    elif step.type == "reflection":
        print(f"  > {step.message}")
    elif step.type == "error":
        print(f"  ✗ {step.message}")


def print_final_answer(answer: FinalAnswer):
    """Print the final answer."""
    print("\n" + "="*70)
    print("💡 Thinking complete")
    print("="*70)
    print(f"\n{answer.content}\n")
    print("="*70)
    print(f"📊 Queries executed: {answer.queries_executed}")
    print(f"📦 Total rows: {answer.total_rows}")
    print("="*70)


def main():
    """Main CLI entrypoint."""
    # Load environment
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)

    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Reasoning Agent CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py "Give me the summary view for recent period"
  python cli.py "Show me breakdown by category for recent period"
  python cli.py "What are the key insights?"
        """
    )
    parser.add_argument(
        "question",
        type=str,
        nargs='?',  # Optional
        help="Natural language question"
    )
    parser.add_argument(
        "--reflection-interval",
        type=int,
        default=4,
        help="Reflect after every N queries (default: 4)"
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=15,
        help="Maximum total Genie queries (default: 15)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--use-router",
        action="store_true",
        help="Enable automatic routing to select appropriate Genie space"
    )
    parser.add_argument(
        "--space-id",
        type=str,
        help="Force specific Genie space ID (skips routing)"
    )
    parser.add_argument(
        "--list-spaces",
        action="store_true",
        help="List available Genie spaces and exit"
    )

    args = parser.parse_args()

    # List spaces mode
    if args.list_spaces:
        from planner.space_registry import get_registry
        registry = get_registry()
        enabled_spaces = registry.list_enabled_spaces()

        print('\n' + '='*70)
        print('Available Genie Spaces')
        print('='*70)

        if not enabled_spaces:
            print('No enabled spaces configured.')
        else:
            for space in enabled_spaces:
                print(f'\n📦 {space.name}')
                print(f'   ID: {space.space_id}')
                print(f'   Description: {space.description}')
                print(f'   Keywords: {", ".join(space.keywords[:5])}...')

        print('\n' + '='*70)
        return 0

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate question required unless listing spaces
    if not args.list_spaces and not args.question:
        parser.error("question is required (unless using --list-spaces)")

    # Load configuration
    try:
        profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
        workspace_url, api_token = read_databricks_config(profile)
        space_id = get_genie_space_id()
        model_name = get_env_variable("LLM_MODEL_NAME", required=True)

        logger.info(f"Profile: {profile}")
        logger.info(f"Workspace: {workspace_url}")
        logger.info(f"Space ID: {space_id[:8]}...")
        logger.info(f"Model: {model_name}")

    except Exception as e:
        print(f"❌ Configuration error: {e}", file=sys.stderr)
        print("\nMake sure your .env file contains:", file=sys.stderr)
        print("  - GENIE_SPACE_ID", file=sys.stderr)
        print("  - LLM_MODEL_NAME", file=sys.stderr)
        print("  - DATABRICKS_PROFILE (optional)", file=sys.stderr)
        return 1

    # Initialize agent
    try:
        agent = ReasoningAgent(
            workspace_url=workspace_url,
            api_token=api_token,
            space_id=space_id if not args.use_router else None,
            model_name=model_name,
            use_router=args.use_router,
            reflection_interval=args.reflection_interval,
            max_total_queries=args.max_queries,
        )
    except Exception as e:
        print(f"❌ Agent initialization failed: {e}", file=sys.stderr)
        return 1

    # Execute query with streaming output
    print(f"\n📝 Question: {args.question}")
    if args.use_router:
        print("🔀 Routing enabled (will auto-select space)")
    elif args.space_id:
        print(f"📌 Forced space: {args.space_id[:8]}...")

    print_thinking_trace()

    try:
        for event in agent.execute(args.question, preferred_space_id=args.space_id):
            if isinstance(event, ThinkingStep):
                print_thinking_step(event)
            elif isinstance(event, FinalAnswer):
                print_final_answer(event)

        return 0

    except Exception as e:
        logger.exception("Execution failed")
        print(f"\n❌ Execution failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
