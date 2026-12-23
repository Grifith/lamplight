"""GenieTelemetry — metrics and structured logging implementation.

Based on production telemetry patterns.
Focused on operational metrics and structured logging.
MLflow tracing is handled separately via @mlflow.trace decorators.
"""

import json
import logging
from typing import Optional
from telemetry_port import TelemetryPort


class GenieTelemetry(TelemetryPort):
    """Concrete telemetry implementation with structured JSON logging.

    Design principles:
    - Structured logging (JSON format for easy parsing)
    - Metrics logged to stdout (not MLflow - MLflow requires active run)
    - Audit events as structured log entries
    - Clear separation: telemetry for metrics, MLflow for tracing
    """

    def __init__(self, log_level: str = "INFO", structured_logging: bool = True):
        """Initialize telemetry with configurable logging.

        Args:
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
            structured_logging: If True, format logs as JSON
        """
        self._logger = logging.getLogger("genie")
        self._logger.setLevel(getattr(logging, log_level.upper()))
        self._structured = structured_logging

        # Setup handler if not already configured
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            if structured_logging:
                handler.setFormatter(logging.Formatter("%(message)s"))
            else:
                handler.setFormatter(logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                ))
            self._logger.addHandler(handler)

    def info(self, message: str, **kwargs) -> None:
        """Log informational message with optional structured data."""
        self._logger.info(self._format(message, **kwargs))

    def warning(self, message: str, **kwargs) -> None:
        """Log warning message with optional structured data."""
        self._logger.warning(self._format(message, **kwargs))

    def error(self, message: str, **kwargs) -> None:
        """Log error message with optional structured data."""
        self._logger.error(self._format(message, **kwargs))

    def increment(self, metric_name: str, value: float = 1.0, tags: Optional[dict] = None) -> None:
        """Log counter metric.

        Note: mlflow.log_metric() requires an active Run — not available everywhere.
        Metrics are captured via trace spans; log to stdout for operational visibility.

        Args:
            metric_name: Name of the metric (e.g., "genie.success")
            value: Metric value (default 1.0 for simple counters)
            tags: Optional tags for filtering/grouping
        """
        log_data = {
            "metric_type": "counter",
            "name": metric_name,
            "value": value,
        }
        if tags:
            log_data["tags"] = tags
        self._logger.info(self._format("metric", **log_data))

    def timing(self, metric_name: str, value_ms: float, tags: Optional[dict] = None) -> None:
        """Log timing metric in milliseconds.

        Args:
            metric_name: Name of the timing metric (e.g., "genie.execution.latency_ms")
            value_ms: Duration in milliseconds
            tags: Optional tags for filtering/grouping
        """
        log_data = {
            "metric_type": "timing",
            "name": metric_name,
            "value_ms": value_ms,
        }
        if tags:
            log_data["tags"] = tags
        self._logger.info(self._format("metric", **log_data))

    def audit(
        self,
        action: str,
        actor: str,
        resource: str,
        outcome: str,
        reason: Optional[str] = None,
        trace_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        """Log auditable event.

        Audit events are structured log entries with action/actor/outcome.
        Used for compliance, security monitoring, and debugging.

        Args:
            action: What action was performed (e.g., "genie_execution", "llm_call")
            actor: Who performed it (user_id, conversation_id, etc.)
            resource: What was accessed (e.g., "space:01ef...", "agent:genie_insights")
            outcome: Result (e.g., "success", "failure", "blocked")
            reason: Optional reason (e.g., error message, guardrail violation)
            trace_id: Optional trace ID for correlation
            metadata: Additional context
        """
        audit_data = {
            "audit": True,
            "action": action,
            "actor": actor,
            "resource": resource,
            "outcome": outcome,
        }

        if reason:
            audit_data["reason"] = reason
        if trace_id:
            audit_data["trace_id"] = trace_id
        if metadata:
            audit_data.update(metadata)

        self._logger.info(json.dumps(audit_data))

    def _format(self, message: str, **kwargs) -> str:
        """Format message based on structured logging setting.

        Args:
            message: Log message
            **kwargs: Additional structured data

        Returns:
            Formatted string (JSON if structured_logging=True)
        """
        if self._structured and kwargs:
            return json.dumps({"message": message, **kwargs})
        elif kwargs:
            # Non-structured: append kwargs as key=value
            extras = " ".join(f"{k}={v}" for k, v in kwargs.items())
            return f"{message} {extras}"
        return message


# Usage example (for reference)
if __name__ == "__main__":
    # Create telemetry instance
    telemetry = GenieTelemetry(log_level="INFO", structured_logging=True)

    # Info log
    telemetry.info("genie_execution_started", conversation_id="abc123", user_id="user@example.com")

    # Metric log
    telemetry.timing("genie.execution.latency_ms", 2345.67, tags={"space_id": "01ef..."})
    telemetry.increment("genie.execution.success", 1.0)

    # Audit log
    telemetry.audit(
        action="genie_query",
        actor="user@example.com",
        resource="space:01ef1234...",
        outcome="success",
        trace_id="trace-abc123",
        metadata={"query_length": 45, "response_time_ms": 2345}
    )

    # Error log
    telemetry.error(
        "genie_execution_failed",
        conversation_id="abc123",
        error="Connection timeout",
        error_type="TimeoutError"
    )