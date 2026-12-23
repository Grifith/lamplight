#!/usr/bin/env python
"""
Comprehensive test suite for the Previous Sessions feature
Tests the complete workflow: create sessions, retrieve them, and restore context
"""

import sys
from pathlib import Path
from memory_system import MemorySystem
from datetime import datetime

def test_memory_system_initialization():
    """Test 1: Initialize memory system"""
    print("\n" + "=" * 70)
    print("TEST 1: Memory System Initialization")
    print("=" * 70)

    try:
        memory = MemorySystem()
        print("✅ Memory system initialized successfully")
        print(f"   Persist dir: {memory.persist_dir}")
        print(f"   ChromaDB available: {memory.chromadb_available}")
        return memory, True
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return None, False


def test_start_new_conversation(memory):
    """Test 2: Start a new conversation"""
    print("\n" + "=" * 70)
    print("TEST 2: Start New Conversation")
    print("=" * 70)

    try:
        conv_id = memory.start_conversation()
        print(f"✅ New conversation started")
        print(f"   Conversation ID: {conv_id}")
        memory.current_conversation_id = conv_id
        return conv_id, True
    except Exception as e:
        print(f"❌ Failed to start conversation: {e}")
        return None, False


def test_add_messages(memory, conv_id):
    """Test 3: Add messages to conversation using short-term memory"""
    print("\n" + "=" * 70)
    print("TEST 3: Add Messages to Conversation")
    print("=" * 70)

    try:
        # Add a user message
        memory.add_short_term_memory(
            content="What is the capital of France?",
            metadata={"type": "user_query", "role": "user"},
            memory_type="message"
        )
        print("✅ Added user message")

        # Add an assistant message
        memory.add_short_term_memory(
            content="The capital of France is Paris.",
            metadata={"type": "assistant_response", "role": "assistant"},
            memory_type="message"
        )
        print("✅ Added assistant message")

        # Add another exchange
        memory.add_short_term_memory(
            content="What is its population?",
            metadata={"type": "user_query", "role": "user"},
            memory_type="message"
        )
        print("✅ Added follow-up question")

        memory.add_short_term_memory(
            content="Paris has a population of approximately 2.1 million people.",
            metadata={"type": "assistant_response", "role": "assistant"},
            memory_type="message"
        )
        print("✅ Added follow-up response")

        return True
    except Exception as e:
        print(f"❌ Failed to add messages: {e}")
        return False


def test_get_all_sessions(memory):
    """Test 4: Retrieve all sessions"""
    print("\n" + "=" * 70)
    print("TEST 4: Get All Sessions")
    print("=" * 70)

    try:
        sessions = memory.get_all_sessions(limit=10)

        if not sessions:
            print("⚠️  No sessions found (might be first run)")
            return [], False

        print(f"✅ Retrieved {len(sessions)} sessions")

        for i, session in enumerate(sessions, 1):
            conv_id = session.get("conversation_id", "unknown")
            msg_count = session.get("message_count", 0)
            last_updated = session.get("last_updated", "")

            print(f"\n   Session {i}:")
            print(f"     ID: {conv_id[:12]}...")
            print(f"     Messages: {msg_count}")
            print(f"     Last Updated: {last_updated[:19] if last_updated else 'Unknown'}")

        return sessions, True
    except Exception as e:
        print(f"❌ Failed to get sessions: {e}")
        return [], False


def test_get_session_messages(memory, conv_id):
    """Test 5: Get messages from specific session"""
    print("\n" + "=" * 70)
    print("TEST 5: Get Session Messages")
    print("=" * 70)

    try:
        messages = memory.get_session_messages(conv_id)

        if not messages:
            print(f"⚠️  No messages found for session {conv_id[:12]}")
            return messages, False

        print(f"✅ Retrieved {len(messages)} messages from session")

        for i, msg in enumerate(messages, 1):
            content = msg.get("content", "")
            msg_type = msg.get("metadata", {}).get("type", "unknown")
            timestamp = msg.get("timestamp", "")

            content_preview = content[:60] + "..." if len(content) > 60 else content
            print(f"\n   Message {i}:")
            print(f"     Type: {msg_type}")
            print(f"     Content: {content_preview}")
            print(f"     Time: {timestamp[:19] if timestamp else 'Unknown'}")

        return messages, True
    except Exception as e:
        print(f"❌ Failed to get messages: {e}")
        return [], False


def test_get_session_summary(memory, conv_id):
    """Test 6: Get session summary"""
    print("\n" + "=" * 70)
    print("TEST 6: Get Session Summary")
    print("=" * 70)

    try:
        summary = memory.get_session_summary(conv_id)

        if not summary or summary.get("message_count", 0) == 0:
            print(f"⚠️  No summary available for session {conv_id[:12]}")
            return summary, False

        print(f"✅ Retrieved session summary")
        print(f"\n   Conversation ID: {summary.get('conversation_id', 'Unknown')[:12]}...")
        print(f"   Total Messages: {summary.get('message_count', 0)}")
        print(f"   User Messages: {summary.get('user_messages', 0)}")
        print(f"   Assistant Messages: {summary.get('assistant_messages', 0)}")
        print(f"   First Message: {summary.get('first_message', 'Unknown')[:50]}...")

        first_time = summary.get('first_timestamp', 'Unknown')
        last_time = summary.get('last_updated', 'Unknown')

        if first_time != 'Unknown':
            first_time = first_time[:19]
        if last_time != 'Unknown':
            last_time = last_time[:19]

        print(f"   Started: {first_time}")
        print(f"   Ended: {last_time}")

        return summary, True
    except Exception as e:
        print(f"❌ Failed to get summary: {e}")
        return {}, False


def test_restore_conversation(memory, conv_id):
    """Test 7: Restore a previous conversation"""
    print("\n" + "=" * 70)
    print("TEST 7: Restore Previous Conversation")
    print("=" * 70)

    try:
        # Load the conversation
        memory.start_conversation(conv_id)
        print(f"✅ Conversation restored: {conv_id[:12]}...")

        # Verify messages are accessible
        messages = memory.get_session_messages(conv_id)
        print(f"✅ Retrieved {len(messages)} messages from restored conversation")

        # Show first message as proof
        if messages:
            first_msg = messages[0]
            print(f"   First message: {first_msg.get('content', '')[:50]}...")

        return True
    except Exception as e:
        print(f"❌ Failed to restore conversation: {e}")
        return False


def test_feature_completeness(memory):
    """Test 8: Verify feature completeness"""
    print("\n" + "=" * 70)
    print("TEST 8: Feature Completeness Check")
    print("=" * 70)

    checks = [
        ("get_all_sessions method", hasattr(memory, 'get_all_sessions')),
        ("get_session_messages method", hasattr(memory, 'get_session_messages')),
        ("get_session_summary method", hasattr(memory, 'get_session_summary')),
        ("start_conversation method", hasattr(memory, 'start_conversation')),
        ("add_short_term_memory method", hasattr(memory, 'add_short_term_memory')),
        ("Memory persist directory", memory.persist_dir.exists()),
    ]

    all_passed = True
    for check_name, result in checks:
        if result:
            print(f"✅ {check_name}")
        else:
            print(f"❌ {check_name}")
            all_passed = False

    return all_passed


def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("PREVIOUS SESSIONS FEATURE - COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print(f"Test Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    test_results = []

    # Test 1: Initialize
    memory, passed = test_memory_system_initialization()
    test_results.append(("Memory System Initialization", passed))

    if not memory:
        print("\n❌ Cannot continue without memory system")
        print_summary(test_results)
        return 1

    # Test 2: Start conversation
    conv_id, passed = test_start_new_conversation(memory)
    test_results.append(("Start New Conversation", passed))

    if not conv_id:
        print("\n❌ Cannot continue without conversation")
        print_summary(test_results)
        return 1

    # Test 3: Add messages
    passed = test_add_messages(memory, conv_id)
    test_results.append(("Add Messages", passed))

    # Test 4: Get all sessions
    sessions, passed = test_get_all_sessions(memory)
    test_results.append(("Get All Sessions", passed))

    # Test 5: Get session messages
    messages, passed = test_get_session_messages(memory, conv_id)
    test_results.append(("Get Session Messages", passed))

    # Test 6: Get session summary
    summary, passed = test_get_session_summary(memory, conv_id)
    test_results.append(("Get Session Summary", passed))

    # Test 7: Restore conversation
    passed = test_restore_conversation(memory, conv_id)
    test_results.append(("Restore Conversation", passed))

    # Test 8: Feature completeness
    passed = test_feature_completeness(memory)
    test_results.append(("Feature Completeness", passed))

    # Print summary
    print_summary(test_results)

    # Return exit code
    all_passed = all(result for _, result in test_results)
    return 0 if all_passed else 1


def print_summary(test_results):
    """Print test results summary"""
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    passed_count = sum(1 for _, result in test_results if result)
    total_count = len(test_results)

    for test_name, result in test_results:
        symbol = "✅" if result else "❌"
        print(f"{symbol} {test_name}")

    print("\n" + "-" * 70)
    print(f"Results: {passed_count}/{total_count} tests passed")

    if passed_count == total_count:
        print("\n🎉 ALL TESTS PASSED!")
        print("The Previous Sessions feature is working correctly.")
        print("\nNext steps:")
        print("  1. Run: streamlit run streamlit_app_langgraph.py")
        print("  2. Have a conversation")
        print("  3. Restart the app")
        print("  4. See your sessions in the sidebar under '📜 Previous Sessions'")
    else:
        print(f"\n⚠️  {total_count - passed_count} test(s) failed")
        print("Please check the output above for details.")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    sys.exit(main())



