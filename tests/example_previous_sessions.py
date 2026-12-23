#!/usr/bin/env python
"""
Example script demonstrating how to use the Previous Sessions feature
"""

from memory_system import MemorySystem
from datetime import datetime

def example_retrieve_sessions():
    """Example: Retrieve all previous sessions"""
    print("=" * 60)
    print("EXAMPLE 1: Retrieve All Previous Sessions")
    print("=" * 60)

    memory = MemorySystem()

    # Get up to 5 most recent sessions
    sessions = memory.get_all_sessions(limit=5)

    if not sessions:
        print("❌ No previous sessions found")
        return

    print(f"✅ Found {len(sessions)} previous sessions:\n")

    for i, session in enumerate(sessions, 1):
        conv_id = session.get("conversation_id", "unknown")
        msg_count = session.get("message_count", 0)
        last_updated = session.get("last_updated", "")

        # Parse timestamp
        try:
            if last_updated:
                dt = datetime.fromisoformat(last_updated)
                formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
            else:
                formatted_time = "Unknown"
        except Exception:
            formatted_time = last_updated

        print(f"{i}. Session ID: {conv_id[:8]}...")
        print(f"   Messages: {msg_count}")
        print(f"   Last Updated: {formatted_time}")
        print()


def example_get_session_messages(conversation_id: str):
    """Example: Get all messages from a specific session"""
    print("=" * 60)
    print(f"EXAMPLE 2: Get Messages from Session {conversation_id[:8]}")
    print("=" * 60)

    memory = MemorySystem()

    messages = memory.get_session_messages(conversation_id)

    if not messages:
        print("❌ No messages found for this session")
        return

    print(f"✅ Retrieved {len(messages)} messages:\n")

    for i, msg in enumerate(messages, 1):
        content = msg.get("content", "")[:100]
        timestamp = msg.get("timestamp", "")
        msg_type = msg.get("metadata", {}).get("type", "unknown")

        print(f"{i}. [{msg_type.upper()}] {content}...")
        print(f"   Time: {timestamp[:19]}\n")


def example_get_session_summary(conversation_id: str):
    """Example: Get summary of a specific session"""
    print("=" * 60)
    print(f"EXAMPLE 3: Get Summary for Session {conversation_id[:8]}")
    print("=" * 60)

    memory = MemorySystem()

    summary = memory.get_session_summary(conversation_id)

    if not summary or summary["message_count"] == 0:
        print("❌ Session not found or empty")
        return

    print("✅ Session Summary:")
    print(f"  Conversation ID: {summary['conversation_id']}")
    print(f"  Total Messages: {summary['message_count']}")
    print(f"  User Messages: {summary.get('user_messages', 0)}")
    print(f"  Assistant Messages: {summary.get('assistant_messages', 0)}")
    print(f"  First Message: {summary['first_message']}")
    print(f"  Session Duration:")
    print(f"    Started: {summary.get('first_timestamp', 'Unknown')[:19]}")
    print(f"    Ended: {summary.get('last_updated', 'Unknown')[:19]}")


def example_load_and_display_session():
    """Example: Full workflow to load and display a session"""
    print("=" * 60)
    print("EXAMPLE 4: Full Workflow - Load and Display Session")
    print("=" * 60)

    memory = MemorySystem()

    # Step 1: Get all sessions
    print("\n📋 Step 1: Retrieving available sessions...")
    sessions = memory.get_all_sessions(limit=3)

    if not sessions:
        print("❌ No sessions available")
        return

    print(f"✅ Found {len(sessions)} sessions")

    # Step 2: Select the most recent one
    selected_session = sessions[0]
    conversation_id = selected_session["conversation_id"]

    print(f"\n🔄 Step 2: Selected most recent session: {conversation_id[:8]}")
    print(f"   Messages in this session: {selected_session['message_count']}")

    # Step 3: Load conversation
    print(f"\n📖 Step 3: Loading conversation...")
    memory.start_conversation(conversation_id)

    # Step 4: Retrieve and display messages
    print(f"\n💬 Step 4: Messages in conversation:")
    messages = memory.get_session_messages(conversation_id)

    for i, msg in enumerate(messages[:3], 1):  # Show first 3 messages
        role = "👤 USER" if "user" in str(msg.get("metadata", {}).get("type", "")).lower() else "🤖 ASSISTANT"
        content = msg.get("content", "")[:80]

        print(f"\n   {i}. {role}")
        print(f"      {content}...")

    if len(messages) > 3:
        print(f"\n   ... and {len(messages) - 3} more messages")

    print(f"\n✅ Session loaded successfully!")


def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("PREVIOUS SESSIONS FEATURE - EXAMPLES")
    print("=" * 60 + "\n")

    # Example 1: Retrieve sessions
    example_retrieve_sessions()

    # Get the first session for remaining examples
    memory = MemorySystem()
    sessions = memory.get_all_sessions(limit=1)

    if sessions:
        conversation_id = sessions[0]["conversation_id"]

        # Example 2: Get messages
        example_get_session_messages(conversation_id)

        # Example 3: Get summary
        example_get_session_summary(conversation_id)

        # Example 4: Full workflow
        example_load_and_display_session()
    else:
        print("\n⚠️  No previous sessions available to demonstrate other examples")
        print("   Run the Streamlit app and have a conversation to create sessions")

    print("\n" + "=" * 60)
    print("EXAMPLES COMPLETE")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

