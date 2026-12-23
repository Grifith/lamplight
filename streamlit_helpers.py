"""Pure data helpers for the Streamlit UI (no Streamlit calls, easy to unit test)."""

from datetime import datetime
from typing import Any, Dict

import pandas as pd


def _message_date(message: Dict[str, Any]) -> str:
    """Return ISO date for message, fallback to today's date."""
    return message.get("date") or datetime.now().date().isoformat()


def build_daily_summary(messages: list) -> pd.DataFrame:
    """Build a per-day summary of messages by role."""
    if not messages:
        return pd.DataFrame()

    rows = [
        {"date": _message_date(msg), "role": msg.get("role", "unknown"), "count": 1}
        for msg in messages
    ]
    df = pd.DataFrame(rows)
    summary = df.groupby(["date", "role"], as_index=False)["count"].sum()
    pivot = summary.pivot(index="date", columns="role", values="count").fillna(0).astype(int)
    pivot["total"] = pivot.sum(axis=1)
    return pivot.reset_index()


def get_verbatim_fallback_status(reasoning_steps: list) -> Dict[str, Any]:
    """Extract verbatim fallback metadata from the Post Processing step details."""
    post_process_step = next(
        (step for step in reasoning_steps if step.get("name") == "Post Processing"),
        {},
    )
    details = post_process_step.get("details") or {}
    return {
        "used": bool(details.get("verbatim_fallback_used", False)),
        "missing_count": int(details.get("missing_verbatim_topics", 0) or 0),
    }
