"""
Common utilities for Databricks Genie Space API scripts.

This module provides shared functionality that can be used across multiple scripts,
including configuration management and common helper functions.
"""

import configparser
import os
from pathlib import Path
from typing import Optional, Tuple

# Try to import python-dotenv for .env file support
try:
    from dotenv import load_dotenv
    load_dotenv()  # Load .env file if it exists
except ImportError:
    # If python-dotenv is not installed, continue without it
    pass


def read_databricks_config(profile: Optional[str] = None) -> Tuple[str, str]:
    """
    Read Databricks host and token.

    Uses the given profile in ~/.databrickscfg. If that file does not exist,
    falls back to the DATABRICKS_HOST and DATABRICKS_TOKEN environment variables
    (useful in containers and CI).

    Args:
        profile: The profile name to read from. If None, uses DATABRICKS_PROFILE env var or defaults to "DEFAULT"

    Returns:
        tuple: (host, token)

    Raises:
        FileNotFoundError: If .databrickscfg doesn't exist and the env vars are not set
        ValueError: If profile is not found in config

    Example:
        >>> workspace_url, api_token = read_databricks_config()
        >>> workspace_url, api_token = read_databricks_config(profile="production")
    """
    if profile is None:
        profile = os.getenv("DATABRICKS_PROFILE", "DEFAULT")

    config_path = Path.home() / ".databrickscfg"

    if not config_path.exists():
        env_host = os.getenv("DATABRICKS_HOST", "").rstrip("/")
        env_token = os.getenv("DATABRICKS_TOKEN", "")
        if env_host and env_token:
            return env_host, env_token
        raise FileNotFoundError(
            f"Databricks config file not found at {config_path}\n"
            f"Run 'databricks configure --token', or set DATABRICKS_HOST and DATABRICKS_TOKEN"
        )

    config = configparser.ConfigParser()
    config.read(config_path)

    if profile not in config:
        available_profiles = list(config.sections())
        raise ValueError(
            f"Profile '{profile}' not found in {config_path}\n"
            f"Available profiles: {available_profiles}"
        )

    host = config[profile].get("host", "").rstrip("/")
    token = config[profile].get("token", "")

    if not host or not token:
        raise ValueError(f"Profile '{profile}' is missing 'host' or 'token' configuration")

    return host, token


def get_env_variable(var_name: str, default: Optional[str] = None, required: bool = False) -> str:
    """
    Get an environment variable with optional default value.

    Args:
        var_name: The environment variable name
        default: Default value if variable is not set
        required: If True, raises ValueError when variable is not found

    Returns:
        The environment variable value or default

    Raises:
        ValueError: If required=True and variable is not found
    """
    value = os.getenv(var_name, default)

    if required and not value:
        raise ValueError(
            f"Required environment variable '{var_name}' is not set.\n"
            f"Please set it in your .env file or as an environment variable."
        )

    return value


def get_llm_model_name() -> str:
    """
    Get the LLM model name from environment variable.

    Returns:
        The LLM model endpoint name

    Raises:
        ValueError: If LLM_MODEL_NAME is not set
    """
    return get_env_variable(
        "LLM_MODEL_NAME",
        required=True
    )


def get_genie_space_id() -> str:
    """
    Get the Genie Space ID from environment variable.

    Returns:
        The Genie Space ID

    Raises:
        ValueError: If GENIE_SPACE_ID is not set
    """
    return get_env_variable(
        "GENIE_SPACE_ID",
        required=True
    )



