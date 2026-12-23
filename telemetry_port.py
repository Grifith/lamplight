"""TelemetryPort — metrics and logging interface.

Focused on operational metrics and structured logging.
Tracing is handled directly by MLflow (via @mlflow.trace decorators).

Inspired by production telemetry architecture patterns.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class TelemetryPort(ABC):
    """Abstract interface for telemetry operations."""

    # ── Logging ──────────────────────────────────────────────
    @abstractmethod
    def info(self, message: str, **kwargs) -> None:
        """Log an informational message with optional structured data."""
        ...

    @abstractmethod
    def warning(self, message: str, **kwargs) -> None:
        """Log a warning message with optional structured data."""
        ...

    @abstractmethod
    def error(self, message: str, **kwargs) -> None:
        """Log an error message with optional structured data."""
        ...

    # ── Metrics ──────────────────────────────────────────────
    @abstractmethod
    def increment(self, metric_name: str, value: float = 1.0, tags: Optional[dict] = None) -> None:
        """Increment a counter metric."""
        ...

    @abstractmethod
    def timing(self, metric_name: str, value_ms: float, tags: Optional[dict] = None) -> None:
        """Record a timing metric in milliseconds."""
        ...

    # ── Audit ────────────────────────────────────────────────
    @abstractmethod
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
        """Log an auditable action (query execution, error, etc.)."""
        ...
