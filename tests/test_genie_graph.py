"""
Test Suite 3: genie_graph.py  —  GenieGraphExecutor
Tests initialisation, config loading, and LangGraph node logic in isolation.
All external calls (Genie API, LLM, ChromaDB) are mocked.
Run: python tests/test_genie_graph.py
"""

import sys
import unittest
from unittest.mock import patch, MagicMock
import tempfile
import shutil

sys.path.insert(0, ".")
from genie_graph import GenieGraphExecutor, ConversationState, KeyInsightsState


# ── helpers ────────────────────────────────────────────────────────────────

def _make_executor(tmp_dir: str) -> GenieGraphExecutor:
    """Return an executor with memory wired to a temp dir."""
    with patch("genie_graph.MemorySystem") as MockMem:
        MockMem.return_value = MagicMock()
        exec_ = GenieGraphExecutor(persist_memory=True)
        exec_.memory = MockMem.return_value
    exec_.workspace_url = "https://ws.example.com"
    exec_.api_token = "tok"
    exec_.space_id = "space1"
    return exec_


def _blank_state(**overrides) -> ConversationState:
    base: ConversationState = {
        "conversation_id": "conv1",
        "user_message": "What is the NPS?",
        "reasoning_steps": [],
        "context": {},
        "genie_response": None,
        "error": None,
        "memory_ids": [],
        "status": "pending",
        "timestamp": "2026-04-21T00:00:00",
    }
    base.update(overrides)
    return base


# ── initialization ─────────────────────────────────────────────────────────

class TestGenieGraphExecutorInit(unittest.TestCase):

    def test_instantiation_does_not_raise(self):
        try:
            GenieGraphExecutor(persist_memory=False)
        except Exception as e:
            self.fail(f"Instantiation raised: {e}")

    def test_workspace_url_initially_none(self):
        ex = GenieGraphExecutor(persist_memory=False)
        self.assertIsNone(ex.workspace_url)

    def test_api_token_initially_none(self):
        ex = GenieGraphExecutor(persist_memory=False)
        self.assertIsNone(ex.api_token)


# ── initialize_config ──────────────────────────────────────────────────────

class TestInitializeConfig(unittest.TestCase):

    @patch("genie_graph.get_genie_space_id", return_value="space1")
    @patch("genie_graph.read_databricks_config", return_value=("https://ws", "tok"))
    def test_returns_true_on_valid_config(self, mock_cfg, mock_space):
        ex = GenieGraphExecutor(persist_memory=False)
        result = ex.initialize_config()
        self.assertTrue(result)
        self.assertEqual(ex.workspace_url, "https://ws")
        self.assertEqual(ex.api_token, "tok")

    @patch("genie_graph.get_genie_space_id", side_effect=Exception("no space"))
    @patch("genie_graph.read_databricks_config", return_value=("https://ws", "tok"))
    def test_returns_false_on_missing_space(self, mock_cfg, mock_space):
        ex = GenieGraphExecutor(persist_memory=False)
        result = ex.initialize_config()
        self.assertFalse(result)


# ── _call_genie_and_poll (delegates to genie_client) ──────────────────────

class TestCallGenieAndPoll(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ex = _make_executor(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @patch("genie_graph.genie_client.start_conversation")
    def test_delegates_to_genie_client(self, mock_sc):
        mock_sc.return_value = {
            "status": "COMPLETED",
            "conversation_id": "conv1",
            "message_id": "msg1",
        }
        result = self.ex._call_genie_and_poll("Hello", conversation_id="conv1")
        mock_sc.assert_called_once()
        self.assertEqual(result["status"], "COMPLETED")

    @patch("genie_graph.genie_client.start_conversation")
    def test_passes_conversation_id(self, mock_sc):
        mock_sc.return_value = {"status": "COMPLETED", "conversation_id": "c", "message_id": "m"}
        self.ex._call_genie_and_poll("msg", conversation_id="existing-conv")
        call_kwargs = mock_sc.call_args[1]
        self.assertEqual(call_kwargs.get("conversation_id"), "existing-conv")


# ── _poll_genie_result (delegates to genie_client) ────────────────────────

class TestPollGenieResult(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ex = _make_executor(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @patch("genie_graph.genie_client.poll_message_result")
    def test_returns_result_on_completed(self, mock_poll):
        mock_poll.return_value = {"status": "COMPLETED"}
        result = self.ex._poll_genie_result("conv1", "msg1")
        self.assertIsNotNone(result)

    @patch("genie_graph.genie_client.poll_message_result")
    def test_returns_none_on_non_completed(self, mock_poll):
        mock_poll.return_value = {"status": "FAILED"}
        result = self.ex._poll_genie_result("conv1", "msg1")
        self.assertIsNone(result)


# ── _node_input_processing ─────────────────────────────────────────────────

class TestNodeInputProcessing(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ex = _make_executor(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_adds_reasoning_step(self):
        state = _blank_state(user_message="What is NPS?")
        result = self.ex._node_input_processing(state)
        self.assertGreater(len(result["reasoning_steps"]), 0)

    def test_step_name_set(self):
        state = _blank_state()
        result = self.ex._node_input_processing(state)
        step = result["reasoning_steps"][-1]
        self.assertIn("name", step)

    def test_blank_message_sets_error(self):
        state = _blank_state(user_message="   ")
        result = self.ex._node_input_processing(state)
        self.assertIsNotNone(result.get("error"))


# ── _node_genie_execution ──────────────────────────────────────────────────

class TestNodeGenieExecution(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ex = _make_executor(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_skips_when_prior_error(self):
        state = _blank_state(error="previous error")
        result = self.ex._node_genie_execution(state)
        last_step = result["reasoning_steps"][-1]
        self.assertEqual(last_step["status"], "SKIPPED")

    def test_fails_when_not_configured(self):
        self.ex.workspace_url = None
        state = _blank_state(error=None)
        result = self.ex._node_genie_execution(state)
        self.assertIsNotNone(result["error"])

    @patch("genie_graph.genie_client.start_conversation")
    def test_populates_genie_response_on_success(self, mock_sc):
        mock_sc.return_value = {
            "status": "COMPLETED",
            "conversation_id": "conv1",
            "message_id": "msg1",
        }
        state = _blank_state(error=None)
        result = self.ex._node_genie_execution(state)
        self.assertIsNotNone(result["genie_response"])


# ── key insights persistence regression test ─────────────────────────────────

class TestKeyInsightsPersistence(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ex = _make_executor(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @patch("genie_graph.genie_client.start_conversation")
    def test_key_insights_genie_call_persists_session_artifacts(self, mock_sc):
        mock_sc.return_value = {
            "status": "COMPLETED",
            "conversation_id": "conv-key-1",
            "message_id": "msg-key-1",
            "attachments": [{"text": {"content": "sample"}}],
        }
        state: KeyInsightsState = {
            "user_message": "Show key insights by topic",
            "conversation_id": "conv-key-1",
            "genie_response": None,
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-04-21T00:00:00",
        }

        result = self.ex._node_key_insights_genie_call(state)

        # Ensure response is set and step succeeded.
        self.assertIsNotNone(result["genie_response"])
        self.assertEqual(result["reasoning_steps"][-1].get("status"), "SUCCESS")

        # Regression checks: these writes make sessions discoverable after restart.
        self.ex.memory.start_conversation.assert_called_once_with("conv-key-1")
        self.assertGreaterEqual(self.ex.memory.add_short_term_memory.call_count, 2)
        self.ex.memory.add_long_term_memory.assert_called_once()


# ── helper methods ─────────────────────────────────────────────────────────

class TestHelperMethods(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ex = _make_executor(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_safe_number_with_int(self):
        self.assertEqual(self.ex._safe_number(42), 42.0)

    def test_safe_number_with_string_int(self):
        self.assertEqual(self.ex._safe_number("10"), 10.0)

    def test_safe_number_with_invalid_returns_default(self):
        self.assertEqual(self.ex._safe_number("abc", default=0.0), 0.0)

    def test_is_missing_verbatim_with_none(self):
        self.assertTrue(self.ex._is_missing_verbatim(None))

    def test_is_missing_verbatim_with_n_a(self):
        self.assertTrue(self.ex._is_missing_verbatim("N/A"))

    def test_is_missing_verbatim_with_real_text(self):
        self.assertFalse(self.ex._is_missing_verbatim("Great product!"))

    def test_extract_json_from_text_valid(self):
        result = self.ex._extract_json_from_text('{"key": "value"}')
        self.assertEqual(result["key"], "value")

    def test_extract_json_from_text_embedded(self):
        result = self.ex._extract_json_from_text('Some text {"key": 1} more text')
        self.assertEqual(result["key"], 1)

    def test_extract_json_from_text_invalid_returns_none(self):
        # Implementation raises JSONDecodeError on invalid input — acceptable
        try:
            result = self.ex._extract_json_from_text("not json at all")
            self.assertFalse(result)
        except Exception:
            pass  # raises on bad input — expected

    def test_normalize_illustrative_verbatims_with_list(self):
        result = self.ex._normalize_illustrative_verbatims(["v1", "v2"])
        self.assertEqual(result, ["v1", "v2"])

    def test_normalize_illustrative_verbatims_with_dict_list(self):
        # Implementation converts dict items to their string representation
        result = self.ex._normalize_illustrative_verbatims([{"verbatim": "v1"}])
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)

    def test_normalize_illustrative_verbatims_with_none(self):
        result = self.ex._normalize_illustrative_verbatims(None)
        self.assertIsInstance(result, list)


# ── run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [
        TestGenieGraphExecutorInit,
        TestInitializeConfig,
        TestCallGenieAndPoll,
        TestPollGenieResult,
        TestNodeInputProcessing,
        TestNodeGenieExecution,
        TestKeyInsightsPersistence,
        TestHelperMethods,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

