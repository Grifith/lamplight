#!/usr/bin/env python3
"""Unit tests for the 3-node Key Insights LangGraph task post-processing rules."""

import json
import os
import unittest
from unittest.mock import patch
from genie_graph import GenieGraphExecutor
from memory_system import MemorySystem
from utils import get_llm_model_name

os.environ.setdefault("LLM_MODEL_NAME", "test-model")


class KeyInsightsTaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.executor = GenieGraphExecutor(persist_memory=False)
        self.expected_model_name = get_llm_model_name()
        self.executor.llm_model_name = self.expected_model_name

    def test_postprocess_preserves_low_volume_topics(self) -> None:
        state = {
            "user_message": "Summarize pain points",
            "conversation_id": "c1",
            "genie_response": {
                "attachments": [
                    {
                        "query": {
                            "query": "select * from feedback_topic_summary",
                            "query_result": [
                                {
                                    "topic": "Checkout experience",
                                    "sentiment": "negative",
                                    "mentions": 40,
                                    "insight": "long payment confirmation",
                                    "verbatim": "Payment spinner took too long",
                                    "country": "US",
                                },
                                {
                                    "topic": "Checkout experience",
                                    "sentiment": "negative",
                                    "mentions": 16,
                                    "insight": "OTP failures",
                                    "verbatim": "OTP never arrived",
                                    "country": "UK",
                                },
                                {
                                    "topic": "Login",
                                    "sentiment": "negative",
                                    "mentions": 20,
                                    "insight": "password reset breaks",
                                    "verbatim": "I could not log in",
                                },
                            ],
                        }
                    }
                ]
            },
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        state = self.executor._node_key_insights_postprocess(state)
        topics = state["topic_candidates"]

        self.assertEqual(len(topics), 2)
        self.assertEqual(topics[0]["topic_name"], "Checkout experience")
        self.assertGreaterEqual(topics[0]["response_count"], 30)
        self.assertTrue(topics[0]["key_insights"])
        self.assertEqual(topics[1]["topic_name"], "Login")
        self.assertEqual(topics[1]["response_count"], 20)

    def test_postprocess_preserves_low_volume_topics_from_llm(self) -> None:
        self.executor.workspace_url = "https://example.databricks.com"
        self.executor.api_token = "token"

        state = {
            "user_message": "Summarize the themes",
            "conversation_id": "c-low-volume-llm",
            "genie_response": {
                "attachments": [
                    {
                        "query": {
                            "query": "select * from feedback_enriched",
                            "query_result": [
                                {
                                    "topic": "App onboarding",
                                    "sentiment": "mixed",
                                    "mentions": 12,
                                    "insight": "setup steps are confusing",
                                    "verbatim": "The first-time setup is confusing",
                                }
                            ],
                        }
                    }
                ]
            },
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        llm_json = json.dumps({
            "executive_summary": "Low-volume onboarding feedback is still included.",
            "topics": [
                {
                    "topic_name": "App onboarding",
                    "response_count": 12,
                    "overall_perception": {
                        "sentiment_distribution": {"mixed": 12},
                        "dominant_sentiment_tags": ["mixed"]
                    },
                    "key_insights": [],
                    "illustrative_verbatims": [
                        "[The first-time setup is confusing]"
                    ],
                    "profile_signals": []
                }
            ]
        })

        with patch.object(self.executor, "_call_postprocess_llm", return_value=llm_json):
            state = self.executor._node_key_insights_postprocess(state)

        self.assertEqual(len(state["topic_candidates"]), 1)
        self.assertEqual(state["topic_candidates"][0]["topic_name"], "App onboarding")
        self.assertEqual(state["topic_candidates"][0]["response_count"], 12)

    def test_postprocess_fetches_missing_verbatims_with_followup_call(self) -> None:
        self.executor.workspace_url = "https://example.databricks.com"
        self.executor.api_token = "token"
        self.executor.space_id = "space"

        state = {
            "user_message": "Summarize onboarding pain points",
            "conversation_id": "c-verbatim-fallback",
            "genie_response": {
                "attachments": [
                    {
                        "query": {
                            "query": "select * from feedback_topic_summary",
                            "query_result": [
                                {
                                    "topic": "App onboarding",
                                    "sentiment": "negative",
                                    "mentions": 18,
                                    "insight": "setup is confusing",
                                    "verbatim": None,
                                }
                            ],
                        }
                    }
                ]
            },
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        followup_response = {
            "attachments": [
                {
                    "query": {
                        "query": "select topic, verbatim from feedback_enriched",
                        "query_result": [
                            {
                                "topic": "App onboarding",
                                "verbatim": "I got lost during account setup",
                            }
                        ],
                    }
                }
            ]
        }

        with patch.object(self.executor, "_call_genie_and_poll", return_value=followup_response) as mocked_followup, \
             patch.object(self.executor, "_enrich_topics_with_llm", return_value={"status": "skipped", "topics": []}):
            state = self.executor._node_key_insights_postprocess(state)

        mocked_followup.assert_called_once()
        self.assertEqual(state["topic_candidates"][0]["topic_name"], "App onboarding")
        self.assertTrue(state["topic_candidates"][0]["illustrative_verbatims"])
        self.assertIn("I got lost during account setup", state["topic_candidates"][0]["illustrative_verbatims"][0])

    def test_postprocess_skips_followup_when_verbatim_exists(self) -> None:
        self.executor.workspace_url = "https://example.databricks.com"
        self.executor.api_token = "token"
        self.executor.space_id = "space"

        state = {
            "user_message": "Summarize onboarding pain points",
            "conversation_id": "c-verbatim-present",
            "genie_response": {
                "attachments": [
                    {
                        "query": {
                            "query": "select * from feedback_topic_summary",
                            "query_result": [
                                {
                                    "topic": "App onboarding",
                                    "sentiment": "negative",
                                    "mentions": 18,
                                    "insight": "setup is confusing",
                                    "verbatim": "The setup flow was confusing",
                                }
                            ],
                        }
                    }
                ]
            },
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        with patch.object(self.executor, "_call_genie_and_poll") as mocked_followup, \
             patch.object(self.executor, "_enrich_topics_with_llm", return_value={"status": "skipped", "topics": []}):
            state = self.executor._node_key_insights_postprocess(state)

        mocked_followup.assert_not_called()
        self.assertIn("The setup flow was confusing", state["topic_candidates"][0]["illustrative_verbatims"][0])

    def test_postprocess_uses_pain_points_as_verbatim_first_pass(self) -> None:
        self.executor.workspace_url = "https://example.databricks.com"
        self.executor.api_token = "token"
        self.executor.space_id = "space"

        state = {
            "user_message": "Summarize onboarding pain points",
            "conversation_id": "c-pain-points-first-pass",
            "genie_response": {
                "attachments": [
                    {
                        "query": {
                            "query": "select * from feedback_topic_summary",
                            "query_result": [
                                {
                                    "topic": "App onboarding",
                                    "sentiment": "negative",
                                    "mentions": 22,
                                    "insight": "setup is confusing",
                                    "verbatim": None,
                                    "pain_points": [
                                        "Users get stuck at OTP verification",
                                        "KYC instructions are unclear",
                                    ],
                                }
                            ],
                        }
                    }
                ]
            },
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        with patch.object(self.executor, "_call_genie_and_poll") as mocked_followup, \
             patch.object(self.executor, "_enrich_topics_with_llm", return_value={"status": "skipped", "topics": []}):
            state = self.executor._node_key_insights_postprocess(state)

        mocked_followup.assert_not_called()
        self.assertIn("Users get stuck at OTP verification", state["topic_candidates"][0]["illustrative_verbatims"][0])

    def test_postprocess_uses_llm_enrichment(self) -> None:
        self.executor.workspace_url = "https://example.databricks.com"
        self.executor.api_token = "token"

        state = {
            "user_message": "Summarize the main pain points",
            "conversation_id": "c-llm",
            "genie_response": {
                "attachments": [
                    {
                        "text": {"content": "Customers complain about delays in checkout."},
                    },
                    {
                        "query": {
                            "query": "select * from feedback_topic_summary",
                            "query_result": [
                                {
                                    "topic": "Checkout experience",
                                    "sentiment": "negative",
                                    "mentions": 40,
                                    "insight": "long payment confirmation",
                                    "verbatim": "Payment spinner took too long",
                                    "country": "US",
                                }
                            ],
                        }
                    }
                ]
            },
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        llm_json = json.dumps({
            "executive_summary": "Checkout issues dominate the feedback.",
            "topics": [
                {
                    "topic_name": "Checkout experience",
                    "response_count": 40,
                    "overall_perception": {
                        "sentiment_distribution": {"negative": 40},
                        "dominant_sentiment_tags": ["negative"]
                    },
                    "key_insights": [
                        {"text": "consumers complain about long payment confirmation", "mentions": 40, "share": 100.0}
                    ],
                    "illustrative_verbatims": [
                        "[Payment spinner took too long] (\"US\")"
                    ],
                    "profile_signals": []
                }
            ]
        })

        with patch.object(self.executor, "_call_postprocess_llm", return_value=llm_json) as mocked_llm:
            state = self.executor._node_key_insights_postprocess(state)

        mocked_llm.assert_called_once()
        self.assertEqual(state["llm_enrichment"]["status"], "success")
        self.assertEqual(state["topic_candidates"][0]["key_insights"][0]["text"], "consumers complain about long payment confirmation")

    def test_formatter_handles_string_based_llm_payload(self) -> None:
        self.executor.workspace_url = "https://example.databricks.com"
        self.executor.api_token = "token"

        state = {
            "user_message": "Summarize onboarding feedback",
            "conversation_id": "c-string-payload",
            "genie_response": {
                "attachments": [
                    {
                        "query": {
                            "query": "select * from feedback_enriched",
                            "query_result": [
                                {
                                    "topic": "App onboarding",
                                    "sentiment": "mixed",
                                    "mentions": 12,
                                    "insight": "setup steps are confusing",
                                    "verbatim": "The first-time setup is confusing",
                                }
                            ],
                        }
                    }
                ]
            },
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        llm_json = json.dumps({
            "executive_summary": "Onboarding has mixed reactions.",
            "topics": [
                {
                    "topic_name": "App onboarding",
                    "response_count": 12,
                    "overall_perception": {
                        "sentiment_distribution": {"mixed": 12},
                        "dominant_sentiment_tags": "mixed"
                    },
                    "key_insights": [
                        "consumers have mixed feelings about the setup steps"
                    ],
                    "illustrative_verbatims": "[The first-time setup is confusing]",
                    "profile_signals": [
                        "New users: 55%"
                    ]
                }
            ]
        })

        with patch.object(self.executor, "_call_postprocess_llm", return_value=llm_json):
            state = self.executor._node_key_insights_postprocess(state)

        state = self.executor._node_key_insights_formatter(state)
        output = state["key_insights_output"]

        self.assertIn("consumers have mixed feelings about the setup steps", output["markdown"])
        self.assertIn("Illustrative Verbatims (strengths, pain points)", output["markdown"])
        self.assertIn("[The first-time setup is confusing]", output["markdown"])

    def test_formatter_returns_markdown_contract(self) -> None:
        state = {
            "user_message": "NPS summary",
            "conversation_id": "c2",
            "genie_response": {},
            "topic_candidates": [
                {
                    "topic_name": "Mobile app stability",
                    "response_count": 35,
                    "overall_perception": {
                        "sentiment_distribution": {"negative": 20, "mixed": 18},
                        "dominant_sentiment_tags": ["negative", "mixed"],
                    },
                    "key_insights": [
                        {"text": "consumers complain app crashes", "mentions": 20, "share": 57.1}
                    ],
                    "illustrative_verbatims": [
                        "[The app crashes on launch] (\"DE\", NPS 2, \"App Open\", Female and 25-34)"
                    ],
                    "profile_signals": [{"characteristic": "Female 25-34", "share": 42.0}],
                }
            ],
            "llm_enrichment": {
                "status": "success",
                "model_name": self.expected_model_name,
                "executive_summary": "App stability is the top theme.",
            },
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        state = self.executor._node_key_insights_formatter(state)
        output = state["key_insights_output"]

        self.assertIsNotNone(output)
        self.assertEqual(output["title"], "Final Consumer Insights")
        self.assertIn("### Final Output", output["markdown"])
        self.assertIn("Overall Perception", output["markdown"])
        self.assertIn("Pain Points", output["markdown"])
        self.assertIn("Illustrative Verbatims (strengths, pain points)", output["markdown"])
        self.assertIn("consumers complain app crashes", output["markdown"])
        self.assertIn("final_sections", output)
        self.assertEqual(output["model_name"], self.expected_model_name)

    def test_formatter_overall_perception_uses_summary_column(self) -> None:
        state = {
            "user_message": "Summarize overall perception",
            "conversation_id": "c-summary",
            "genie_response": {},
            "topic_candidates": [
                {
                    "topic_name": "App onboarding",
                    "response_count": 20,
                    "summary": "Consumers report onboarding is confusing but improving.",
                    "overall_perception": {
                        "sentiment_distribution": {"negative": 12, "mixed": 8},
                        "dominant_sentiment_tags": ["negative"],
                    },
                    "key_insights": [
                        {"text": "consumers complain setup is confusing", "mentions": 12, "share": 60.0}
                    ],
                    "illustrative_verbatims": ["[Setup is confusing]"] ,
                    "profile_signals": [],
                }
            ],
            "llm_enrichment": {
                "status": "fallback",
                "model_name": self.expected_model_name,
            },
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": "2026-01-01T00:00:00",
        }

        state = self.executor._node_key_insights_formatter(state)
        output = state["key_insights_output"]
        self.assertIn("Consumers report onboarding is confusing but improving.", output["markdown"])

    def test_prompt_prioritizes_summary_for_overall_perception(self) -> None:
        prompt = self.executor._build_key_insights_llm_prompt(
            user_message="Summarize customer feedback",
            raw_text="",
            processed_topics=[]
        )
        self.assertIn(
            "For overall_perception, use the summary column as the primary source when available",
            prompt,
        )

    def test_call_genie_and_poll_reuses_existing_conversation(self) -> None:
        self.executor.workspace_url = "https://example.databricks.com"
        self.executor.api_token = "token"
        self.executor.space_id = "space"

        class _MockResponse:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._payload

        with patch("genie_client.requests.post", return_value=_MockResponse({"message_id": "m1"})) as mocked_post, \
             patch("genie_client.poll_message_result", return_value={"status": "COMPLETED"}):
            result = self.executor._call_genie_and_poll("hello", conversation_id="conv-123")

        called_endpoint = mocked_post.call_args[0][0]
        called_payload = mocked_post.call_args[1]["json"]
        self.assertIn("/conversations/conv-123/messages", called_endpoint)
        self.assertEqual(called_payload, {"content": "hello"})
        self.assertEqual(result.get("conversation_id"), "conv-123")

    def test_genie_execution_rebinds_memory_to_genie_conversation_id(self) -> None:
        executor = GenieGraphExecutor(persist_memory=True)
        executor.workspace_url = "https://example.databricks.com"
        executor.api_token = "token"
        executor.space_id = "space"

        # Seed memory with a provisional conversation ID to mimic first-turn pre-Genie writes.
        provisional_id = "local-temp-id"
        executor.memory.start_conversation(provisional_id)

        state = {
            "conversation_id": provisional_id,
            "user_message": "test",
            "reasoning_steps": [],
            "context": {},
            "genie_response": None,
            "error": None,
            "memory_ids": [],
            "status": "processing",
            "timestamp": "2026-01-01T00:00:00",
        }

        with patch.object(
            executor,
            "_call_genie_and_poll",
            return_value={"conversation_id": "genie-456", "message_id": "m1", "status": "COMPLETED"},
        ):
            updated = executor._node_genie_execution(state)

        self.assertEqual(updated["conversation_id"], "genie-456")
        self.assertEqual(executor.memory.conversation_id, "genie-456")


if __name__ == "__main__":
    unittest.main()

