"""Unit tests for the pure Streamlit UI helpers."""

import unittest

from streamlit_helpers import build_daily_summary, get_verbatim_fallback_status


class DailySummaryTests(unittest.TestCase):
    def test_empty(self):
        self.assertTrue(build_daily_summary([]).empty)

    def test_counts_per_day_and_role(self):
        df = build_daily_summary([
            {"role": "user", "date": "2026-01-01"},
            {"role": "assistant", "date": "2026-01-01"},
            {"role": "user", "date": "2026-01-02"},
        ])
        day1 = df[df["date"] == "2026-01-01"].iloc[0]
        self.assertEqual(day1["user"], 1)
        self.assertEqual(day1["assistant"], 1)
        self.assertEqual(day1["total"], 2)
        self.assertEqual(df[df["date"] == "2026-01-02"].iloc[0]["total"], 1)


class VerbatimFallbackTests(unittest.TestCase):
    def test_no_post_processing_step(self):
        self.assertEqual(get_verbatim_fallback_status([]), {"used": False, "missing_count": 0})

    def test_reads_post_processing_details(self):
        steps = [{"name": "Post Processing", "details": {"verbatim_fallback_used": True, "missing_verbatim_topics": 3}}]
        self.assertEqual(get_verbatim_fallback_status(steps), {"used": True, "missing_count": 3})


if __name__ == "__main__":
    unittest.main()
