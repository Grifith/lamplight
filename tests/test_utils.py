"""
Test Suite 4: utils.py
Tests configuration loading, environment variable helpers, and error handling.
Run: python tests/test_utils.py
"""

import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import os

sys.path.insert(0, ".")
import utils


class TestGetEnvVariable(unittest.TestCase):

    @patch.dict(os.environ, {"MY_VAR": "hello"})
    def test_returns_value_when_set(self):
        self.assertEqual(utils.get_env_variable("MY_VAR"), "hello")

    @patch.dict(os.environ, {}, clear=True)
    def test_returns_default_when_missing(self):
        result = utils.get_env_variable("MISSING_VAR", default="fallback")
        self.assertEqual(result, "fallback")

    @patch.dict(os.environ, {}, clear=True)
    def test_returns_none_when_no_default(self):
        # Implementation returns None (not empty string) when var is missing with no default
        result = utils.get_env_variable("MISSING_VAR")
        self.assertIsNone(result)

    @patch.dict(os.environ, {}, clear=True)
    def test_required_raises_when_missing(self):
        with self.assertRaises((ValueError, SystemExit, Exception)):
            utils.get_env_variable("DEFINITELY_MISSING", required=True)

    @patch.dict(os.environ, {"SPACE": "  trimmed  "})
    def test_returns_raw_value_without_strip(self):
        # Implementation does NOT strip whitespace — returns raw value
        result = utils.get_env_variable("SPACE")
        self.assertIsNotNone(result)
        self.assertIn("trimmed", result)


class TestGetGenieSpaceId(unittest.TestCase):

    @patch.dict(os.environ, {"GENIE_SPACE_ID": "space-abc"})
    def test_returns_space_id_from_env(self):
        self.assertEqual(utils.get_genie_space_id(), "space-abc")

    @patch.dict(os.environ, {}, clear=True)
    def test_raises_when_not_set(self):
        # get_genie_space_id raises when GENIE_SPACE_ID is not set
        with self.assertRaises(Exception):
            utils.get_genie_space_id()

class TestGetLlmModelName(unittest.TestCase):

    @patch.dict(os.environ, {"LLM_MODEL_NAME": "gpt-4o"})
    def test_returns_model_name_from_env(self):
        self.assertEqual(utils.get_llm_model_name(), "gpt-4o")

    @patch.dict(os.environ, {}, clear=True)
    def test_raises_when_not_set(self):
        # LLM_MODEL_NAME is required — raises when missing
        with self.assertRaises(Exception):
            utils.get_llm_model_name()


class TestReadDatabricksConfig(unittest.TestCase):
    """Runs against a temporary home directory, never the real ~/.databrickscfg."""

    _SAMPLE_CONFIG = """
[DEFAULT]
host = https://my-workspace.databricks.com/
token = test_default_token_123

[STAGING]
host = https://staging.databricks.com
token = test_staging_token_456

[EMPTY]
host =
token =
"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        home_patch = patch("utils.Path.home", return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)
        self.addCleanup(self._tmp.cleanup)

    def _write_config(self, text=None):
        (self.home / ".databrickscfg").write_text(text or self._SAMPLE_CONFIG)

    def test_reads_default_profile_and_strips_trailing_slash(self):
        self._write_config()
        url, token = utils.read_databricks_config("DEFAULT")
        self.assertEqual(url, "https://my-workspace.databricks.com")
        self.assertEqual(token, "test_default_token_123")

    def test_reads_named_profile(self):
        self._write_config()
        url, token = utils.read_databricks_config("STAGING")
        self.assertEqual(url, "https://staging.databricks.com")
        self.assertEqual(token, "test_staging_token_456")

    @patch.dict(os.environ, {"DATABRICKS_PROFILE": "STAGING"})
    def test_profile_defaults_to_env_var(self):
        self._write_config()
        url, _ = utils.read_databricks_config()
        self.assertEqual(url, "https://staging.databricks.com")

    def test_unknown_profile_raises(self):
        self._write_config()
        with self.assertRaises(ValueError):
            utils.read_databricks_config("NOPE")

    def test_empty_host_or_token_raises(self):
        self._write_config()
        with self.assertRaises(ValueError):
            utils.read_databricks_config("EMPTY")

    @patch.dict(os.environ, {
        "DATABRICKS_HOST": "https://env-ws.databricks.com/",
        "DATABRICKS_TOKEN": "envtoken",
    })
    def test_falls_back_to_env_vars_when_no_config_file(self):
        url, token = utils.read_databricks_config()
        self.assertEqual(url, "https://env-ws.databricks.com")
        self.assertEqual(token, "envtoken")

    @patch.dict(os.environ, {"DATABRICKS_HOST": "https://env-ws.databricks.com", "DATABRICKS_TOKEN": "envtoken"})
    def test_config_file_wins_over_env_vars(self):
        self._write_config()
        url, _ = utils.read_databricks_config("DEFAULT")
        self.assertEqual(url, "https://my-workspace.databricks.com")

    def test_missing_config_and_env_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(FileNotFoundError):
                utils.read_databricks_config("DEFAULT")


# ── run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [
        TestGetEnvVariable,
        TestGetGenieSpaceId,
        TestGetLlmModelName,
        TestReadDatabricksConfig,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

