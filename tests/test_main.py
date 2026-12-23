"""
Test Suite 5: main.py  —  CLI entry point
Tests run_cli, run_streamlit, config loading, and argument routing.
Run: python tests/test_main.py
"""

import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, ".")
import main


class TestRunCli(unittest.TestCase):

    @patch("main.genie_client.start_conversation")
    @patch("main._load_config")
    def test_returns_0_on_completed(self, mock_cfg, mock_sc):
        mock_cfg.return_value = ("DEFAULT", "https://ws", "tok", "space1")
        mock_sc.return_value = {
            "status": "COMPLETED",
            "conversation_id": "c1",
            "message_id": "m1",
        }
        rc = main.run_cli("Hello", max_retries=5, retry_interval=0)
        self.assertEqual(rc, 0)

    @patch("main.genie_client.start_conversation")
    @patch("main._load_config")
    def test_returns_1_on_failed(self, mock_cfg, mock_sc):
        mock_cfg.return_value = ("DEFAULT", "https://ws", "tok", "space1")
        mock_sc.return_value = {
            "status": "FAILED",
            "conversation_id": "c1",
            "message_id": "m1",
        }
        rc = main.run_cli("Hello", max_retries=5, retry_interval=0)
        self.assertEqual(rc, 1)

    @patch("main._load_config", side_effect=Exception("bad config"))
    def test_returns_1_on_config_error(self, _):
        rc = main.run_cli("Hello", max_retries=5, retry_interval=0)
        self.assertEqual(rc, 1)

    @patch("main.genie_client.start_conversation")
    @patch("main._load_config")
    def test_calls_start_conversation_with_message(self, mock_cfg, mock_sc):
        mock_cfg.return_value = ("DEFAULT", "https://ws", "tok", "space1")
        mock_sc.return_value = {
            "status": "COMPLETED",
            "conversation_id": "c",
            "message_id": "m",
        }
        main.run_cli("My question", max_retries=3, retry_interval=0)
        call_args = mock_sc.call_args
        self.assertEqual(call_args[1].get("message") or call_args[0][3], "My question")


class TestRunStreamlit(unittest.TestCase):

    @patch("main.subprocess.call", return_value=0)
    @patch("main.Path.exists", return_value=True)
    def test_returns_subprocess_exit_code(self, _, mock_call):
        rc = main.run_streamlit(8501)
        self.assertEqual(rc, 0)

    @patch("main.Path.exists", return_value=False)
    def test_returns_1_when_app_not_found(self, _):
        rc = main.run_streamlit(8501)
        self.assertEqual(rc, 1)

    @patch("main.subprocess.call", return_value=0)
    @patch("main.Path.exists", return_value=True)
    def test_uses_correct_port(self, _, mock_call):
        main.run_streamlit(9999)
        cmd = mock_call.call_args[0][0]
        self.assertIn("9999", cmd)

    @patch("main.subprocess.call", return_value=0)
    @patch("main.Path.exists", return_value=True)
    def test_runs_streamlit_command(self, _, mock_call):
        main.run_streamlit(8501)
        cmd = mock_call.call_args[0][0]
        self.assertIn("streamlit", cmd)
        self.assertIn("streamlit_app_langgraph.py", " ".join(cmd))


class TestLoadEnv(unittest.TestCase):

    @patch("main.load_dotenv")
    @patch("main.Path.exists", return_value=True)
    def test_loads_dotenv_when_file_exists(self, _, mock_dotenv):
        main._load_env()
        mock_dotenv.assert_called_once()

    @patch("main.load_dotenv")
    @patch("main.Path.exists", return_value=False)
    def test_skips_dotenv_when_file_missing(self, _, mock_dotenv):
        main._load_env()
        mock_dotenv.assert_not_called()


class TestLoadConfig(unittest.TestCase):

    @patch("main.get_genie_space_id", return_value="space1")
    @patch("main.read_databricks_config", return_value=("https://ws", "tok"))
    @patch("main.get_env_variable", return_value="DEFAULT")
    def test_returns_four_tuple(self, *_):
        result = main._load_config()
        self.assertEqual(len(result), 4)
        self.assertIsInstance(result[0], str)  # profile
        self.assertIsInstance(result[1], str)  # workspace_url
        self.assertIsInstance(result[2], str)  # api_token
        self.assertIsInstance(result[3], str)  # space_id


# ── run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [
        TestRunCli,
        TestRunStreamlit,
        TestLoadEnv,
        TestLoadConfig,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

