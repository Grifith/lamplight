"""
Thin wrapper around Databricks Genie REST API.
Reuses existing genie_client.py functions but provides a class interface for the reasoning agent.
"""

import time
import logging
from typing import Optional, Dict, Any

import genie_client as base_genie_client

logger = logging.getLogger(__name__)


class GenieClient:
    """Wrapper around Databricks Genie REST API."""

    def __init__(
        self,
        workspace_url: str,
        api_token: str,
        space_id: str,
        max_retries: int = 30,
        retry_interval: int = 2,
        timeout: int = 120,
    ):
        """
        Initialize Genie client.

        Args:
            workspace_url: Databricks workspace URL
            api_token: Databricks API token (redacted in logs)
            space_id: Genie space ID
            max_retries: Maximum number of polling retries
            retry_interval: Seconds between poll attempts
            timeout: Total timeout in seconds
        """
        self.workspace_url = workspace_url
        self.api_token = api_token
        self.space_id = space_id
        self.max_retries = max_retries
        self.retry_interval = retry_interval
        self.timeout = timeout
        self.conversation_id: Optional[str] = None

        logger.info(
            f"GenieClient initialized - workspace: {workspace_url}, "
            f"space: {space_id[:8]}..., token: {'*' * 8}"
        )

    def execute_query(
        self, question: str, reuse_conversation: bool = True
    ) -> Dict[str, Any]:
        """
        Execute a query against the Genie API.

        Args:
            question: Natural language question for Genie
            reuse_conversation: Whether to reuse existing conversation_id

        Returns:
            Dict containing:
                - conversation_id: Conversation ID
                - message_id: Message ID
                - status: Final status (COMPLETED, FAILED, CANCELLED)
                - attachments: List of result attachments
                - error: Error message if failed
        """
        conversation_id = self.conversation_id if reuse_conversation else None

        try:
            # Use existing genie_client.start_conversation which handles both
            # new conversations and continuing existing ones
            result = base_genie_client.start_conversation(
                workspace_url=self.workspace_url,
                api_token=self.api_token,
                space_id=self.space_id,
                message=question,
                conversation_id=conversation_id,
                max_retries=self.max_retries,
                retry_interval=self.retry_interval,
            )

            # Store conversation ID for reuse
            if result.get("conversation_id"):
                self.conversation_id = result["conversation_id"]

            return result

        except Exception as e:
            logger.error(f"Genie query failed: {e}")
            return {
                "status": "FAILED",
                "error": str(e),
                "conversation_id": conversation_id or "unknown",
                "message_id": "unknown",
                "attachments": [],
            }

    def reset_conversation(self) -> None:
        """Reset conversation ID to start a fresh conversation."""
        self.conversation_id = None
        logger.info("Conversation reset")