"""
Demonstration of LangGraph Memory System with Genie
Shows the complete flow with detailed reasoning steps
"""

import logging
from genie_graph import GenieGraphExecutor
import json
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "█" * 80)
    print(f"  {title}")
    print("█" * 80)


def demonstrate_graph_execution():
    """
    Demonstrate the LangGraph execution with memory system.
    Shows:
    1. Memory initialization
    2. Context retrieval
    3. Reasoning steps
    4. Genie execution
    5. Memory persistence
    """

    print_section("🚀 LANGGRAPH GENIE EXECUTOR DEMONSTRATION")

    # Initialize executor
    print("\n📍 Initializing Executor...")
    executor = GenieGraphExecutor(persist_memory=True)

    # Load configuration
    print("📍 Loading Databricks Configuration...")
    if not executor.initialize_config():
        print("❌ Failed to load configuration. Using demo mode.")
        print("   Make sure GENIE_SPACE_ID and DATABRICKS_PROFILE are set in .env")
        print("\n💡 Demo mode: Showing graph execution without real API calls")
        return demo_without_api(executor)

    print("✅ Configuration loaded successfully")

    # Execute conversation
    print_section("💬 EXECUTING CONVERSATION")

    test_queries = [
        "What is the distribution of consumers by NPS segment?",
    ]

    for query in test_queries:
        print(f"\n📌 Query: {query}\n")

        try:
            result = executor.execute(query)

            # Print reasoning summary
            print("\n" + executor.get_reasoning_summary(result))

            # Print key results
            if result["genie_response"]:
                print("\n📊 GENIE RESPONSE SUMMARY")
                print("=" * 70)

                response = result["genie_response"]
                status = response.get("status", "unknown")
                print(f"Status: {status}")

                attachments = response.get("attachments", [])
                print(f"Attachments: {len(attachments)}")

                # Show text response
                for attachment in attachments:
                    if "text" in attachment:
                        content = attachment["text"].get("content", "")
                        print(f"\n{content[:300]}...")
                        break

            # Print memory stats
            if executor.memory:
                stats = executor.memory.get_memory_stats()
                print("\n📦 MEMORY STATISTICS")
                print("=" * 70)
                print(f"Short-term items: {stats['short_term_items']}")
                print(f"Long-term items: {stats['long_term_items']}")
                print(f"Context items: {stats['context_items']}")

        except Exception as e:
            print(f"❌ Error executing conversation: {e}")
            logger.exception("Conversation execution failed")


def demo_without_api(executor):
    """
    Demonstrate graph execution without actual API calls.
    Useful for testing the graph structure and memory system.
    """

    print_section("💬 EXECUTING CONVERSATION (DEMO MODE)")

    # Simulate initialization
    executor.memory.start_conversation()

    test_query = "What is the distribution of consumers by NPS segment?"
    print(f"\n📌 Query: {test_query}\n")

    # Add some demo context
    executor.memory.add_context("user_name", "Demo User")
    executor.memory.add_context("company", "Acme Corp")
    executor.memory.add_short_term_memory(
        content="Previously asked about NPS trends",
        metadata={"type": "context"},
        memory_type="historical_query"
    )

    # Execute the graph
    result = executor.execute(test_query)

    # Print results
    print("\n" + executor.get_reasoning_summary(result))

    # Show memory contents
    print("\n📦 MEMORY CONTENTS")
    print("=" * 70)

    if executor.memory:
        stats = executor.memory.get_memory_stats()
        print(f"Short-term items: {stats['short_term_items']}")
        print(f"Long-term items: {stats['long_term_items']}")
        print(f"Context items: {stats['context_items']}")

        # Show conversation summary
        summary = executor.memory.get_conversation_summary()
        print(f"\nConversation Summary:")
        print(f"  ID: {summary['conversation_id']}")
        print(f"  Messages: {summary['message_count']}")
        print(f"  Context Keys: {summary['context_keys']}")


def demonstrate_memory_retrieval():
    """
    Demonstrate memory retrieval capabilities.
    """

    print_section("🔍 MEMORY RETRIEVAL DEMONSTRATION")

    from memory_system import MemorySystem

    memory = MemorySystem(persist_dir="./demo_memory")

    # Start conversation
    conv_id = memory.start_conversation()
    print(f"\n📍 Conversation ID: {conv_id}\n")

    # Add various memories
    print("Adding memories...")

    memories = [
        ("Consumer satisfaction increased by 15% in Q3", "metric"),
        ("Detractors mainly complained about delivery times", "insight"),
        ("Top NPS driver is product quality", "pattern"),
        ("Promoters appreciated customer service", "observation"),
    ]

    for content, m_type in memories:
        memory.add_short_term_memory(
            content=content,
            metadata={"type": m_type},
            memory_type="analysis"
        )
        print(f"  ✓ {content}")

    # Retrieve memories
    print("\n🔎 Retrieving memories...")
    query = "What do customers think about delivery?"

    results = memory.retrieve_short_term_memory(query, top_k=3)

    print(f"\nQuery: {query}")
    print(f"Results: {len(results)}")

    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['content']}")
        print(f"   Relevance: {1 - result['distance']:.2f}" if result['distance'] else "")

    # Export memory
    print("\n💾 Exporting memory...")
    export_file = memory.export_memory_state()
    print(f"✓ Exported to: {export_file}")


def demonstrate_reasoning_flow():
    """
    Demonstrate the step-by-step reasoning flow.
    """

    print_section("🧠 REASONING FLOW DEMONSTRATION")

    print("""
This demonstrates the 7-step reasoning process:

1️⃣  INPUT PROCESSING
    └─ Validates user message
    └─ Checks message format and length
    
2️⃣  CONTEXT RETRIEVAL
    └─ Queries short-term memory
    └─ Queries long-term memory
    └─ Compiles relevant context
    
3️⃣  REASONING & PLANNING
    └─ Analyzes query intent
    └─ Matches context patterns
    └─ Creates execution plan
    
4️⃣  MEMORY STORAGE
    └─ Stores user message
    └─ Stores reasoning steps
    └─ Updates conversation state
    
5️⃣  GENIE EXECUTION
    └─ Calls Databricks Genie API
    └─ Polls for completion
    └─ Captures results
    
6️⃣  RESPONSE FORMATTING
    └─ Parses attachments
    └─ Extracts insights
    └─ Formats output
    
7️⃣  MEMORY PERSISTENCE
    └─ Stores insights long-term
    └─ Indexes generated queries
    └─ Exports conversation state
    """)


def show_memory_architecture():
    """
    Show the memory system architecture.
    """

    print_section("🏗️  MEMORY ARCHITECTURE")

    print("""
┌─────────────────────────────────────────────────────────────────┐
│                    CONVERSATION STATE                            │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Short-term Memory (Session)                              │  │
│  │  ├─ Current message                                       │  │
│  │  ├─ Reasoning steps (1-7)                                │  │
│  │  ├─ Context variables                                    │  │
│  │  └─ API responses                                        │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  ChromaDB Collections                                      │  │
│  │  ├─ short_term_memory (semantic search)                  │  │
│  │  │  └─ Current conversation messages                     │  │
│  │  ├─ long_term_memory (semantic search)                   │  │
│  │  │  └─ Insights, patterns, conclusions                  │  │
│  │  └─ context_memory (semantic search)                     │  │
│  │     └─ Contextual information                            │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Persistent Storage                                        │  │
│  │  ├─ memory_db/chroma.parquet (embeddings)                │  │
│  │  ├─ memory_exports/*.json (conversation states)          │  │
│  │  └─ logs/*.log (execution logs)                          │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
    """)


def main():
    """Main demonstration function."""

    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "  LANGGRAPH MEMORY SYSTEM WITH GENIE API INTEGRATION".center(78) + "║")
    print("║" + "  Demonstrating Reasoning, Memory, and Conversation Flow".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝")

    # Show architecture
    show_memory_architecture()

    # Show reasoning flow
    demonstrate_reasoning_flow()

    # Demonstrate memory retrieval
    print_section("🔬 RUNNING DEMONSTRATIONS")

    print("\n1️⃣  Memory Retrieval Demo")
    demonstrate_memory_retrieval()

    print("\n2️⃣  Graph Execution Demo")
    demonstrate_graph_execution()

    print_section("✅ DEMONSTRATION COMPLETE")

    print("""
📚 Key Files Created:
  • memory_system.py - Memory management with ChromaDB
  • genie_graph.py - LangGraph implementation with 7 nodes
  • genie_demo.py - This demonstration script
  
🎯 Next Steps:
  1. Review memory_system.py for memory architecture
  2. Check genie_graph.py for node implementations
  3. Run this script: python genie_demo.py
  4. Explore memory_db/ for persistent storage
  5. Check logs for execution details
  
📖 Documentation:
  See LANGGRAPH_MEMORY_GUIDE.md for detailed documentation
    """)


if __name__ == "__main__":
    main()

