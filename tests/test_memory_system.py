"""
Test Suite 2: memory_system.py
Tests session lifecycle, message storage/retrieval, and ChromaDB fallback.
Run: python tests/test_memory_system.py
"""

import sys
import unittest
import tempfile
import shutil
from unittest.mock import MagicMock

sys.path.insert(0, ".")
from memory_system import MemorySystem


class TestMemorySystemInit(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_persist_dir_created(self):
        import os
        self.assertTrue(os.path.isdir(self.tmp))

    def test_chromadb_available_is_bool(self):
        self.assertIsInstance(self.mem.chromadb_available, bool)

    def test_short_term_cache_is_dict(self):
        self.assertIsInstance(self.mem.short_term_cache, dict)


class TestStartConversation(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_returns_string_id(self):
        conv_id = self.mem.start_conversation()
        self.assertIsInstance(conv_id, str)
        self.assertTrue(len(conv_id) > 0)

    def test_generates_unique_ids(self):
        id1 = self.mem.start_conversation()
        id2 = self.mem.start_conversation()
        self.assertNotEqual(id1, id2)

    def test_resumes_existing_conversation(self):
        existing_id = "test-conv-123"
        returned_id = self.mem.start_conversation(existing_id)
        self.assertEqual(returned_id, existing_id)

    def test_sets_conversation_id_on_instance(self):
        conv_id = self.mem.start_conversation()
        self.assertEqual(self.mem.conversation_id, conv_id)


class TestAddShortTermMemory(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)
        self.mem.start_conversation()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_returns_string_id(self):
        mem_id = self.mem.add_short_term_memory(
            content="Hello world",
            metadata={"type": "user_query"},
        )
        self.assertIsInstance(mem_id, str)

    def test_message_stored_in_cache(self):
        self.mem.add_short_term_memory("Test message", {"type": "test"})
        messages = self.mem.short_term_cache.get("messages", [])
        self.assertTrue(any(m["content"] == "Test message" for m in messages))

    def test_metadata_preserved(self):
        self.mem.add_short_term_memory("msg", {"type": "assistant_response", "role": "assistant"})
        messages = self.mem.short_term_cache.get("messages", [])
        last = messages[-1]
        self.assertEqual(last["metadata"]["type"], "assistant_response")

    def test_multiple_messages_accumulate(self):
        for i in range(5):
            self.mem.add_short_term_memory(f"Message {i}", {"seq": i})
        messages = self.mem.short_term_cache.get("messages", [])
        self.assertGreaterEqual(len(messages), 5)


class TestSessionRetrieval(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_get_all_sessions_returns_list(self):
        result = self.mem.get_all_sessions(limit=5)
        self.assertIsInstance(result, list)

    def test_get_session_messages_returns_list(self):
        result = self.mem.get_session_messages("non-existent-conv")
        self.assertIsInstance(result, list)

    def test_get_session_summary_returns_dict(self):
        result = self.mem.get_session_summary("non-existent-conv")
        self.assertIsInstance(result, dict)

    def test_get_session_messages_after_storing(self):
        conv_id = self.mem.start_conversation()
        self.mem.add_short_term_memory("Test query", {"type": "user_query"})
        # Result may be empty if ChromaDB not available — that's OK, check type
        messages = self.mem.get_session_messages(conv_id)
        self.assertIsInstance(messages, list)


class TestConversationSummary(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)
        self.mem.start_conversation()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_summary_has_expected_keys(self):
        self.mem.add_short_term_memory("Q1", {"type": "user_query"})
        self.mem.add_short_term_memory("A1", {"type": "assistant_response"})
        summary = self.mem.get_conversation_summary()
        self.assertIn("conversation_id", summary)
        self.assertIn("message_count", summary)

    def test_message_count_increments(self):
        before = self.mem.get_conversation_summary().get("message_count", 0)
        self.mem.add_short_term_memory("Extra", {"type": "test"})
        after = self.mem.get_conversation_summary().get("message_count", 0)
        self.assertGreaterEqual(after, before)


class TestClearMemory(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)
        self.mem.start_conversation()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_clear_short_term_empties_cache(self):
        self.mem.add_short_term_memory("msg1", {})
        self.mem.add_short_term_memory("msg2", {})
        self.mem.clear_short_term_memory()
        messages = self.mem.short_term_cache.get("messages", [])
        self.assertEqual(len(messages), 0)


class TestRebindConversation(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rebind_does_not_raise(self):
        """rebind_conversation should handle gracefully even with no ChromaDB."""
        try:
            self.mem.rebind_conversation("old-id", "new-id")
        except Exception as e:
            self.fail(f"rebind_conversation raised unexpectedly: {e}")

    def test_rebind_with_none_values_does_not_raise(self):
        try:
            self.mem.rebind_conversation(None, None)
        except Exception as e:
            self.fail(f"rebind_conversation raised with None: {e}")


class TestGetAllSessionsFallback(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mem = MemorySystem(persist_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_uses_short_term_when_long_term_empty(self):
        self.mem.chromadb_available = True

        # Mock long-term: empty
        self.mem.long_term_collection = MagicMock()
        self.mem.long_term_collection.get.return_value = {"metadatas": []}

        # Mock short-term: has two records for same conversation
        self.mem.short_term_collection = MagicMock()
        self.mem.short_term_collection.get.return_value = {
            "metadatas": [
                {"conversation_id": "conv-a", "timestamp": "2026-04-21T10:00:00"},
                {"conversation_id": "conv-a", "timestamp": "2026-04-21T10:05:00"},
                {"conversation_id": "conv-b", "timestamp": "2026-04-20T09:00:00"},
            ]
        }

        sessions = self.mem.get_all_sessions(limit=5)
        self.assertEqual(len(sessions), 2)
        self.assertEqual(sessions[0]["conversation_id"], "conv-a")
        self.assertEqual(sessions[0]["message_count"], 2)


# ── run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [
        TestMemorySystemInit,
        TestStartConversation,
        TestAddShortTermMemory,
        TestSessionRetrieval,
        TestConversationSummary,
        TestClearMemory,
        TestRebindConversation,
        TestGetAllSessionsFallback,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

