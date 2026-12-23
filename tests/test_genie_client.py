"""
Test Suite 1: genie_client.py
Tests all three public functions with mocked HTTP calls.
Run: python tests/test_genie_client.py
"""

import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, ".")
import genie_client


# ── helpers ────────────────────────────────────────────────────────────────

def _mock_response(json_data: dict, status_code: int = 200) -> MagicMock:
    m = MagicMock()
    m.json.return_value = json_data
    m.status_code = status_code
    m.raise_for_status = MagicMock()
    return m


# ── get_conversation_message ───────────────────────────────────────────────

class TestGetConversationMessage(unittest.TestCase):

    @patch("genie_client.requests.get")
    def test_returns_json_on_success(self, mock_get):
        mock_get.return_value = _mock_response({"status": "COMPLETED", "message_id": "m1"})
        result = genie_client.get_conversation_message(
            "https://ws", "tok", "space1", "conv1", "m1"
        )
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["message_id"], "m1")

    @patch("genie_client.requests.get")
    def test_correct_endpoint_built(self, mock_get):
        mock_get.return_value = _mock_response({"status": "COMPLETED"})
        genie_client.get_conversation_message("https://ws", "tok", "s1", "c1", "m1")
        call_url = mock_get.call_args[0][0]
        self.assertIn("/genie/spaces/s1/conversations/c1/messages/m1", call_url)

    @patch("genie_client.requests.get")
    def test_raises_on_http_error(self, mock_get):
        err_response = MagicMock(status_code=403)
        mock_get.return_value.raise_for_status.side_effect = (
            __import__("requests").exceptions.HTTPError(response=err_response)
        )
        with self.assertRaises(Exception):
            genie_client.get_conversation_message("https://ws", "tok", "s", "c", "m")

    @patch("genie_client.requests.get")
    def test_bearer_token_in_header(self, mock_get):
        mock_get.return_value = _mock_response({"status": "COMPLETED"})
        genie_client.get_conversation_message("https://ws", "mytoken", "s", "c", "m")
        headers = mock_get.call_args[1]["headers"]
        self.assertEqual(headers["Authorization"], "Bearer mytoken")


# ── poll_message_result ────────────────────────────────────────────────────

class TestPollMessageResult(unittest.TestCase):

    @patch("genie_client.requests.get")
    def test_returns_on_completed(self, mock_get):
        mock_get.return_value = _mock_response({"status": "COMPLETED", "message_id": "m1"})
        result = genie_client.poll_message_result(
            "https://ws", "tok", "s1", "c1", "m1", max_retries=3, retry_interval=0
        )
        self.assertEqual(result["status"], "COMPLETED")

    @patch("genie_client.requests.get")
    def test_returns_on_failed(self, mock_get):
        mock_get.return_value = _mock_response({"status": "FAILED"})
        result = genie_client.poll_message_result(
            "https://ws", "tok", "s1", "c1", "m1", max_retries=3, retry_interval=0
        )
        self.assertEqual(result["status"], "FAILED")

    @patch("genie_client.get_conversation_message")
    def test_polls_multiple_times_before_completion(self, mock_gcm):
        mock_gcm.side_effect = [
            {"status": "EXECUTING_QUERY"},
            {"status": "EXECUTING_QUERY"},
            {"status": "COMPLETED"},
        ]
        result = genie_client.poll_message_result(
            "https://ws", "tok", "s1", "c1", "m1", max_retries=5, retry_interval=0
        )
        self.assertEqual(mock_gcm.call_count, 3)
        self.assertEqual(result["status"], "COMPLETED")

    @patch("genie_client.get_conversation_message")
    def test_timeout_returns_dict_with_timeout_status(self, mock_gcm):
        mock_gcm.side_effect = Exception("network error")
        result = genie_client.poll_message_result(
            "https://ws", "tok", "s1", "c1", "m1", max_retries=2, retry_interval=0
        )
        self.assertEqual(result["status"], "timeout")

    @patch("genie_client.get_conversation_message")
    def test_skips_404_and_retries(self, mock_gcm):
        import requests as req
        http_err = req.exceptions.HTTPError(response=MagicMock(status_code=404))
        mock_gcm.side_effect = [http_err, {"status": "COMPLETED"}]
        result = genie_client.poll_message_result(
            "https://ws", "tok", "s1", "c1", "m1", max_retries=5, retry_interval=0
        )
        self.assertEqual(result["status"], "COMPLETED")


# ── start_conversation ─────────────────────────────────────────────────────

class TestStartConversation(unittest.TestCase):

    @patch("genie_client.poll_message_result")
    @patch("genie_client.requests.post")
    def test_new_conversation_uses_start_endpoint(self, mock_post, mock_poll):
        mock_post.return_value = _mock_response(
            {"conversation_id": "conv1", "message_id": "msg1"}
        )
        mock_poll.return_value = {
            "status": "COMPLETED", "conversation_id": "conv1", "message_id": "msg1"
        }
        genie_client.start_conversation("https://ws", "tok", "s1", "Hello")
        call_url = mock_post.call_args[0][0]
        self.assertIn("start-conversation", call_url)

    @patch("genie_client.poll_message_result")
    @patch("genie_client.requests.post")
    def test_existing_conversation_uses_messages_endpoint(self, mock_post, mock_poll):
        mock_post.return_value = _mock_response(
            {"conversation_id": "conv1", "message_id": "msg2"}
        )
        mock_poll.return_value = {
            "status": "COMPLETED", "conversation_id": "conv1", "message_id": "msg2"
        }
        genie_client.start_conversation(
            "https://ws", "tok", "s1", "Follow-up", conversation_id="conv1"
        )
        call_url = mock_post.call_args[0][0]
        self.assertIn("conversations/conv1/messages", call_url)

    @patch("genie_client.poll_message_result")
    @patch("genie_client.requests.post")
    def test_result_contains_conversation_and_message_id(self, mock_post, mock_poll):
        mock_post.return_value = _mock_response(
            {"conversation_id": "conv1", "message_id": "msg1"}
        )
        mock_poll.return_value = {"status": "COMPLETED"}
        result = genie_client.start_conversation("https://ws", "tok", "s1", "Hi")
        self.assertIn("conversation_id", result)
        self.assertIn("message_id", result)

    @patch("genie_client.requests.post")
    def test_returns_initial_response_when_no_ids(self, mock_post):
        """If Genie returns no ids, return initial response immediately."""
        mock_post.return_value = _mock_response({"status": "PENDING"})
        result = genie_client.start_conversation("https://ws", "tok", "s1", "Hi")
        self.assertEqual(result["status"], "PENDING")

    @patch("genie_client.poll_message_result")
    @patch("genie_client.requests.post")
    def test_title_truncated_to_100_chars(self, mock_post, mock_poll):
        mock_post.return_value = _mock_response(
            {"conversation_id": "c", "message_id": "m"}
        )
        mock_poll.return_value = {"status": "COMPLETED"}
        long_message = "A" * 200
        genie_client.start_conversation("https://ws", "tok", "s1", long_message)
        payload = mock_post.call_args[1]["json"]
        self.assertEqual(len(payload["title"]), 100)


# ── run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestGetConversationMessage))
    suite.addTests(loader.loadTestsFromTestCase(TestPollMessageResult))
    suite.addTests(loader.loadTestsFromTestCase(TestStartConversation))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

