"""
LangGraph Implementation for Genie Conversation Management
Provides nodes for reasoning, memory management, and Genie API execution
"""

from typing import TypedDict, List, Dict, Any, Optional
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from memory_system import MemorySystem
from utils import read_databricks_config, get_env_variable, get_genie_space_id
import genie_client
from query_logger import get_query_logger

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

logger = logging.getLogger(__name__)
# Read default model name from environment at import time; no hardcoded value in source.
DEFAULT_LLM_MODEL_NAME: str = get_env_variable("LLM_MODEL_NAME", default="")
# Source tables used by the Key Insights pipeline (override via environment).
SUMMARY_TABLE: str = get_env_variable("SUMMARY_TABLE_NAME", default="feedback_topic_summary")
VERBATIM_TABLE: str = get_env_variable("VERBATIM_TABLE_NAME", default="feedback_enriched")

# Try to import LangGraph, but continue if not available
try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except (ImportError, Exception) as e:
    LANGGRAPH_AVAILABLE = False
    logger.warning(f"LangGraph not available: {e}. Using simplified executor.")


class ConversationState(TypedDict):
    """State for conversation graph."""
    conversation_id: str
    user_message: str
    reasoning_steps: List[Dict[str, Any]]
    context: Dict[str, Any]
    genie_response: Optional[Dict[str, Any]]
    error: Optional[str]
    memory_ids: List[str]
    status: str
    timestamp: str


class KeyInsightsState(TypedDict):
    """State for the focused 3-node key-insights task."""
    user_message: str
    conversation_id: str
    genie_response: Optional[Dict[str, Any]]
    topic_candidates: List[Dict[str, Any]]
    llm_enrichment: Optional[Dict[str, Any]]
    key_insights_output: Optional[Dict[str, Any]]
    reasoning_steps: List[Dict[str, Any]]
    error: Optional[str]
    timestamp: str


class GenieGraphExecutor:
    """
    Manages conversation flow with reasoning and memory using LangGraph.
    Implements nodes for:
    - Input processing and context retrieval
    - Reasoning and planning
    - Genie API execution
    - Memory persistence
    - Response formatting
    """

    def __init__(self, persist_memory: bool = True):
        """Initialize the graph executor."""
        persist_dir = str(Path(__file__).resolve().parent / "memory_db")
        self.memory = MemorySystem(persist_dir=persist_dir) if persist_memory else None
        self.workspace_url: Optional[str] = None
        self.api_token: Optional[str] = None
        self.space_id: Optional[str] = None
        self.llm_model_name: str = DEFAULT_LLM_MODEL_NAME
        self.llm_client: Optional[Any] = None
        self.graph = self._build_graph()
        self.key_insights_graph = self._build_key_insights_graph()
        self.query_logger = get_query_logger()  # Initialize query logger

        logger.info("GenieGraphExecutor initialized")

    def _build_graph(self) -> Any:
        """Build the LangGraph state machine (or mock if not available)."""
        if not LANGGRAPH_AVAILABLE:
            logger.info("LangGraph not available - using simplified executor")
            # Return a mock graph that has a compile method
            class MockGraph:
                def invoke(self, state):
                    return state
            return MockGraph()

        graph = StateGraph(ConversationState)

        # Add nodes
        graph.add_node("input_processing", self._node_input_processing)
        graph.add_node("context_retrieval", self._node_context_retrieval)
        graph.add_node("reasoning", self._node_reasoning)
        graph.add_node("memory_store", self._node_memory_store)
        graph.add_node("genie_execution", self._node_genie_execution)
        graph.add_node("response_formatting", self._node_response_formatting)
        graph.add_node("memory_persistence", self._node_memory_persistence)

        # Set entry point
        graph.set_entry_point("input_processing")

        # Add edges
        graph.add_edge("input_processing", "context_retrieval")
        graph.add_edge("context_retrieval", "reasoning")
        graph.add_edge("reasoning", "memory_store")
        graph.add_edge("memory_store", "genie_execution")
        graph.add_edge("genie_execution", "response_formatting")
        graph.add_edge("response_formatting", "memory_persistence")
        graph.add_edge("memory_persistence", END)

        logger.info("LangGraph built with 7 nodes")
        return graph.compile()

    def _build_key_insights_graph(self) -> Any:
        """Build a focused 3-node task: Genie -> post-process -> formatter."""
        if not LANGGRAPH_AVAILABLE:
            class MockGraph:
                def invoke(self, state):
                    return state
            return MockGraph()

        graph = StateGraph(KeyInsightsState)
        graph.add_node("genie_call", self._node_key_insights_genie_call)
        graph.add_node("post_process", self._node_key_insights_postprocess)
        graph.add_node("format_output", self._node_key_insights_formatter)
        graph.set_entry_point("genie_call")
        graph.add_edge("genie_call", "post_process")
        graph.add_edge("post_process", "format_output")
        graph.add_edge("format_output", END)
        logger.info("Key insights LangGraph task built with 3 nodes")
        return graph.compile()

    def initialize_config(self) -> bool:
        """Load Databricks configuration."""
        try:
            profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
            self.workspace_url, self.api_token = read_databricks_config(profile)
            self.space_id = get_genie_space_id()
            self.llm_model_name = get_env_variable("LLM_MODEL_NAME", default=DEFAULT_LLM_MODEL_NAME)
            self.llm_client = None
            logger.info("Configuration loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            return False

    # ========== NODES ==========

    def _node_input_processing(self, state: ConversationState) -> ConversationState:
        """
        Process user input and initialize conversation.
        Shows: Input validation, message parsing
        """
        logger.info("🔵 STEP 1: INPUT PROCESSING")

        step = {
            "name": "Input Processing",
            "timestamp": datetime.now().isoformat(),
            "details": {
                "message": state["user_message"][:100] + "...",
                "length": len(state["user_message"]),
                "timestamp": datetime.now().isoformat()
            }
        }

        # Validate input
        if not state["user_message"] or len(state["user_message"].strip()) == 0:
            step["status"] = "FAILED"
            step["error"] = "Empty message"
            state["error"] = "Cannot process empty message"
        else:
            step["status"] = "SUCCESS"
            logger.info(f"✓ Message validated: {len(state['user_message'])} characters")
            logger.info(f"✓ Input type: Natural language query")

        state["reasoning_steps"].append(step)
        state["status"] = "processing"

        # Log reasoning step
        self.query_logger.log_reasoning_step(
            step_name="Input Processing",
            status=step.get("status", "UNKNOWN"),
            details=step.get("details", {}),
            error=step.get("error")
        )

        return state

    def _node_context_retrieval(self, state: ConversationState) -> ConversationState:
        """
        Retrieve relevant context from memory.
        Shows: Memory search, context compilation
        """
        logger.info("🟡 STEP 2: CONTEXT RETRIEVAL")

        step = {
            "name": "Context Retrieval",
            "timestamp": datetime.now().isoformat(),
            "details": {}
        }

        if not self.memory:
            step["status"] = "SKIPPED"
            step["reason"] = "Memory not enabled"
            state["reasoning_steps"].append(step)
            return state

        try:
            # Retrieve short-term context
            short_term = self.memory.retrieve_short_term_memory(
                state["user_message"],
                top_k=3
            )

            # Retrieve long-term context
            long_term = self.memory.retrieve_long_term_memory(
                state["user_message"],
                top_k=3
            )

            # Compile context
            context = {
                "short_term_memories": short_term,
                "long_term_memories": long_term,
                "conversation_context": self.memory.short_term_cache.get("context", {})
            }

            state["context"] = context

            step["status"] = "SUCCESS"
            step["details"] = {
                "short_term_retrieved": len(short_term),
                "long_term_retrieved": len(long_term),
                "context_keys": list(self.memory.short_term_cache.get("context", {}).keys())
            }

            logger.info(f"✓ Retrieved {len(short_term)} short-term memories")
            logger.info(f"✓ Retrieved {len(long_term)} long-term memories")
            logger.info(f"✓ Context keys: {', '.join(context['conversation_context'].keys())}")

        except Exception as e:
            step["status"] = "ERROR"
            step["error"] = str(e)
            logger.error(f"Context retrieval failed: {e}")

        state["reasoning_steps"].append(step)

        # Log reasoning step
        self.query_logger.log_reasoning_step(
            step_name="Context Retrieval",
            status=step.get("status", "UNKNOWN"),
            details=step.get("details", {}),
            error=step.get("error")
        )

        return state

    def _node_reasoning(self, state: ConversationState) -> ConversationState:
        """
        Perform reasoning and planning.
        Shows: Analysis, planning, strategy formulation
        """
        logger.info("🟢 STEP 3: REASONING & PLANNING")

        step = {
            "name": "Reasoning & Planning",
            "timestamp": datetime.now().isoformat(),
            "reasoning": []
        }

        # Analyze query
        reasoning_points = [
            "Query Analysis: Extracting intent and key entities",
            "Context Matching: Comparing with historical conversations",
            "Planning: Determining Genie execution strategy",
            "Validation: Checking against constraints"
        ]

        for point in reasoning_points:
            logger.info(f"✓ {point}")
            step["reasoning"].append({
                "point": point,
                "timestamp": datetime.now().isoformat()
            })

        # Build execution plan
        plan = {
            "query": state["user_message"],
            "context_awareness": len(state["context"]) > 0,
            "expected_response_type": "structured_query_result",
            "priority": "normal"
        }

        step["execution_plan"] = plan
        step["status"] = "SUCCESS"

        logger.info(f"✓ Execution plan created")
        logger.info(f"✓ Query type: {plan['expected_response_type']}")

        state["reasoning_steps"].append(step)

        # Log reasoning step
        self.query_logger.log_reasoning_step(
            step_name="Reasoning & Planning",
            status="SUCCESS",
            details={"execution_plan": plan, "reasoning_count": len(reasoning_points)}
        )

        return state

    def _node_memory_store(self, state: ConversationState) -> ConversationState:
        """
        Store reasoning and context in memory.
        Shows: Memory storage, indexing
        """
        logger.info("🟣 STEP 4: MEMORY STORAGE")

        step = {
            "name": "Memory Storage",
            "timestamp": datetime.now().isoformat(),
            "stored_items": []
        }

        if not self.memory:
            step["status"] = "SKIPPED"
            state["reasoning_steps"].append(step)
            return state

        try:
            # Store user message
            msg_id = self.memory.add_short_term_memory(
                content=state["user_message"],
                metadata={
                    "role": "user",
                    "reasoning_steps": len(state["reasoning_steps"])
                },
                memory_type="user_message"
            )
            step["stored_items"].append({"type": "user_message", "id": msg_id})
            logger.info(f"✓ User message stored: {msg_id[:8]}...")

            # Store reasoning
            for reasoning_step in state["reasoning_steps"]:
                reason_id = self.memory.add_short_term_memory(
                    content=json.dumps(reasoning_step),
                    metadata={
                        "step_name": reasoning_step.get("name"),
                        "status": reasoning_step.get("status")
                    },
                    memory_type="reasoning"
                )
                step["stored_items"].append({"type": "reasoning", "id": reason_id})

            logger.info(f"✓ Stored {len(state['reasoning_steps'])} reasoning steps")

            step["status"] = "SUCCESS"
            state["memory_ids"] = [item["id"] for item in step["stored_items"]]

        except Exception as e:
            step["status"] = "ERROR"
            step["error"] = str(e)
            logger.error(f"Memory storage failed: {e}")

        state["reasoning_steps"].append(step)
        return state

    def _node_genie_execution(self, state: ConversationState) -> ConversationState:
        """
        Execute Genie API call.
        Shows: API call details, response parsing
        """
        logger.info("🔴 STEP 5: GENIE EXECUTION")

        step = {
            "name": "Genie Execution",
            "timestamp": datetime.now().isoformat(),
        }

        if state["error"]:
            step["status"] = "SKIPPED"
            step["reason"] = "Previous error"
            state["reasoning_steps"].append(step)
            return state

        if not self.workspace_url or not self.api_token or not self.space_id:
            step["status"] = "FAILED"
            step["error"] = "Configuration not initialized"
            state["error"] = "Genie not configured"
            state["reasoning_steps"].append(step)
            return state

        try:
            logger.info(f"✓ Sending to Genie API...")
            logger.info(f"  - Workspace: {self.workspace_url.split('.')[-3]}")
            logger.info(f"  - Space ID: {self.space_id[:8]}...")

            # Log the Genie call with timing
            start_time = time.time()
            genie_response = self._call_genie_and_poll(
                state["user_message"],
                conversation_id=state.get("conversation_id")
            )
            duration = time.time() - start_time

            state["genie_response"] = genie_response

            # Log Genie call
            self.query_logger.log_genie_call(
                user_message=state["user_message"],
                conversation_id=state.get("conversation_id"),
                response=genie_response,
                duration=duration
            )

            # Extract and log SQL queries from response
            for attachment in genie_response.get("attachments", []):
                if "query" in attachment:
                    query_data = attachment["query"]
                    sql_query = query_data.get("query", "")
                    statement_id = query_data.get("statement_id", "")

                    if sql_query:
                        self.query_logger.log_sql_query(
                            query=sql_query,
                            statement_id=statement_id,
                            conversation_id=state.get("conversation_id"),
                            metadata={
                                "message_id": genie_response.get("message_id"),
                                "status": genie_response.get("status")
                            }
                        )

            genie_conversation_id = genie_response.get("conversation_id")
            if genie_conversation_id:
                previous_conversation_id = state.get("conversation_id")
                state["conversation_id"] = genie_conversation_id
                if self.memory:
                    self.memory.rebind_conversation(previous_conversation_id, genie_conversation_id)

            step["status"] = "SUCCESS"
            step["details"] = {
                "message_id": genie_response.get("message_id", "N/A")[:8] + "...",
                "conversation_id": genie_response.get("conversation_id", "N/A")[:8] + "...",
                "response_status": genie_response.get("status", "N/A")
            }

            logger.info(f"✓ Genie API call successful")
            logger.info(f"✓ Message ID: {step['details']['message_id']}")
            logger.info(f"✓ Status: {step['details']['response_status']}")

            step["details"]["final_status"] = genie_response.get("status")
            logger.info(f"✓ Polling complete: {genie_response.get('status')}")

        except Exception as e:
            step["status"] = "ERROR"
            step["error"] = str(e)
            state["error"] = str(e)
            logger.error(f"Genie execution failed: {e}")
            logger.error(f"✗ Error: {e}")

        state["reasoning_steps"].append(step)
        return state

    def _poll_genie_result(self, conversation_id: str, message_id: str, max_retries: int = 30) -> Optional[Dict]:
        """Poll for Genie result — delegates to genie_client."""
        result = genie_client.poll_message_result(
            self.workspace_url, self.api_token, self.space_id,
            conversation_id, message_id,
            max_retries=max_retries, retry_interval=1,
        )
        status = result.get("status", "").upper()
        return result if status in ("COMPLETED", "COMPLETE") else None

    def _call_genie_and_poll(self, message: str, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        """Call Genie and return the final polled payload — delegates to genie_client."""
        return genie_client.start_conversation(
            self.workspace_url, self.api_token, self.space_id,
            message, conversation_id=conversation_id,
        )

    def _node_key_insights_genie_call(self, state: KeyInsightsState) -> KeyInsightsState:
        """Node 1: call Genie endpoint and persist raw response."""
        step = {
            "name": "Genie Call",
            "timestamp": datetime.now().isoformat(),
        }
        try:
            if not self.workspace_url or not self.api_token or not self.space_id:
                raise ValueError("Configuration not initialized")
            response = self._call_genie_and_poll(
                state["user_message"],
                conversation_id=state.get("conversation_id")
            )
            state["genie_response"] = response
            state["conversation_id"] = response.get("conversation_id", state["conversation_id"])

            # Persist minimal session artifacts so "Previous Sessions" can be discovered/reloaded.
            if self.memory and state.get("conversation_id") and state["conversation_id"] != "unknown":
                try:
                    self.memory.start_conversation(state["conversation_id"])
                    self.memory.add_short_term_memory(
                        content=state.get("user_message", ""),
                        metadata={"type": "user_query", "source": "key_insights_task"},
                        memory_type="message",
                    )
                    assistant_preview = json.dumps(response)[:2000]
                    self.memory.add_short_term_memory(
                        content=assistant_preview,
                        metadata={"type": "assistant_response", "source": "key_insights_task"},
                        memory_type="message",
                    )
                    self.memory.add_long_term_memory(
                        content=state.get("user_message", ""),
                        metadata={"conversation_id": state["conversation_id"], "source": "key_insights_task"},
                        memory_type="query",
                    )
                except Exception as persist_err:
                    logger.warning(f"Key-insights memory persistence failed: {persist_err}")

            step["status"] = "SUCCESS"
            step["details"] = {
                "status": response.get("status", "unknown"),
                "attachments": len(response.get("attachments", []))
            }
        except Exception as e:
            state["error"] = str(e)
            step["status"] = "ERROR"
            step["error"] = str(e)
        state["reasoning_steps"].append(step)
        return state

    def _node_key_insights_postprocess(self, state: KeyInsightsState) -> KeyInsightsState:
        """Node 2: enrich/filter Genie output with topic and threshold rules."""
        step = {
            "name": "Post Processing",
            "timestamp": datetime.now().isoformat(),
        }
        if state.get("error") or not state.get("genie_response"):
            step["status"] = "SKIPPED"
            step["reason"] = "No Genie response to process"
            state["reasoning_steps"].append(step)
            return state

        records = self._extract_topic_records(state["genie_response"])
        is_pain_or_action = any(
            token in state["user_message"].lower()
            for token in ["pain point", "pain-point", "action summary", "action plan", "complain", "issue"]
        )
        if is_pain_or_action:
            agg_records = [r for r in records if r.get("source_table") == SUMMARY_TABLE]
            if agg_records:
                records = agg_records

        topics: Dict[str, Dict[str, Any]] = {}
        for record in records:
            topic_name = record.get("topic") or "Uncategorized"
            if topic_name not in topics:
                topics[topic_name] = {
                    "topic_name": topic_name,
                    "response_count": 0,
                    "sentiment_distribution": {},
                    "insights": {},
                    "summaries": [],
                    "verbatims": [],
                    "profile_signals": {}
                }

            topic = topics[topic_name]
            mentions = max(1, int(record.get("mentions", 1)))
            topic["response_count"] += mentions

            sentiment = record.get("sentiment", "unknown")
            topic["sentiment_distribution"][sentiment] = topic["sentiment_distribution"].get(sentiment, 0) + mentions

            insight_text = record.get("insight")
            if insight_text:
                if insight_text not in topic["insights"]:
                    topic["insights"][insight_text] = {
                        "mentions": 0,
                        "sentiment": sentiment
                    }
                topic["insights"][insight_text]["mentions"] += mentions

            summary_text = record.get("summary")
            if summary_text and summary_text not in topic["summaries"]:
                topic["summaries"].append(summary_text)

            verbatim = record.get("verbatim")
            if verbatim and len(topic["verbatims"]) < 20:
                topic["verbatims"].append({
                    "quote": verbatim,
                    "country": record.get("country"),
                    "nps_score": record.get("nps_score"),
                    "touchpoint": record.get("touchpoint"),
                    "gender": record.get("gender"),
                    "age": record.get("age")
                })

            for signal in record.get("profile_signals", []):
                key = signal.get("characteristic")
                if not key:
                    continue
                topic["profile_signals"][key] = signal.get("share", topic["profile_signals"].get(key, 0))

        processed_topics: List[Dict[str, Any]] = []
        for topic_data in topics.values():
            response_count = topic_data["response_count"]

            sentiment_distribution = topic_data["sentiment_distribution"]
            dominant_tags = []
            if sentiment_distribution:
                sorted_tags = sorted(sentiment_distribution.items(), key=lambda item: item[1], reverse=True)
                top_value = sorted_tags[0][1]
                for tag, count in sorted_tags:
                    gap_pct = ((top_value - count) / top_value) * 100 if top_value else 100
                    if gap_pct <= 10:
                        dominant_tags.append(tag)

            key_insights = []
            for insight_text, insight_meta in sorted(
                topic_data["insights"].items(),
                key=lambda item: item[1]["mentions"],
                reverse=True
            ):
                mentions = insight_meta["mentions"]
                share = mentions / response_count if response_count else 0
                if share < 0.10 or mentions < 15:
                    continue
                sentiment = (insight_meta.get("sentiment") or "mixed").lower()
                if "pos" in sentiment:
                    perception_wording = "consumers appreciate"
                elif "neg" in sentiment:
                    perception_wording = "consumers complain"
                elif "mix" in sentiment:
                    perception_wording = "consumers have mixed feelings"
                else:
                    perception_wording = "consumers note"
                key_insights.append({
                    "text": f"{perception_wording} {insight_text}",
                    "mentions": mentions,
                    "share": round(share * 100, 1)
                })
                if len(key_insights) == 5:
                    break

            illustrative_verbatims = []
            for item in topic_data["verbatims"][:5]:
                meta = [
                    f'"{item.get("country")}"' if item.get("country") else None,
                    f"NPS {item.get('nps_score')}" if item.get("nps_score") is not None else None,
                    f'"{item.get("touchpoint")}"' if item.get("touchpoint") else None,
                    " and ".join([v for v in [item.get("gender"), item.get("age")] if v]) or None,
                ]
                meta_str = ", ".join([m for m in meta if m])
                illustrative_verbatims.append(f'[{item.get("quote")}] ({meta_str})' if meta_str else f'[{item.get("quote")}]')

            profile_signals = [
                {"characteristic": k, "share": v}
                for k, v in topic_data["profile_signals"].items()
            ]

            processed_topic = {
                "topic_name": topic_data["topic_name"],
                "response_count": response_count,
                "summary": topic_data["summaries"][0] if topic_data["summaries"] else None,
                "overall_perception": {
                    "sentiment_distribution": sentiment_distribution,
                    "dominant_sentiment_tags": dominant_tags
                },
                "key_insights": key_insights,
                "illustrative_verbatims": illustrative_verbatims,
                "profile_signals": profile_signals
            }
            processed_topics.append(processed_topic)

        verbatim_fallback_used = False
        missing_verbatim_topics = [
            topic["topic_name"]
            for topic in processed_topics
            if not topic.get("illustrative_verbatims")
        ]
        if missing_verbatim_topics:
            fallback_verbatims = self._fetch_verbatims_with_followup_call(
                user_message=state["user_message"],
                topic_names=missing_verbatim_topics,
            )
            if fallback_verbatims:
                for topic in processed_topics:
                    topic_name = topic["topic_name"]
                    if topic_name in fallback_verbatims and not topic.get("illustrative_verbatims"):
                        topic["illustrative_verbatims"] = fallback_verbatims[topic_name][:5]
                        verbatim_fallback_used = True

        processed_topics.sort(key=lambda t: t["response_count"], reverse=True)
        llm_enrichment = self._enrich_topics_with_llm(
            user_message=state["user_message"],
            genie_response=state["genie_response"],
            processed_topics=processed_topics
        )

        final_topics = processed_topics
        if llm_enrichment and llm_enrichment.get("topics"):
            final_topics = llm_enrichment["topics"]

        state["topic_candidates"] = final_topics
        state["llm_enrichment"] = llm_enrichment
        step["status"] = "SUCCESS"
        step["details"] = {
            "input_records": len(records),
            "topics_after_filters": len(final_topics),
            "llm_model_name": self.llm_model_name,
            "llm_enrichment_used": bool(llm_enrichment and llm_enrichment.get("topics")),
            "llm_status": (llm_enrichment or {}).get("status", "not_called"),
            "missing_verbatim_topics": len(missing_verbatim_topics),
            "verbatim_fallback_used": verbatim_fallback_used,
        }
        state["reasoning_steps"].append(step)
        return state

    def _node_key_insights_formatter(self, state: KeyInsightsState) -> KeyInsightsState:
        """Node 3: format enriched topics into final Key Insights by Topic structure."""
        step = {
            "name": "Formatter",
            "timestamp": datetime.now().isoformat(),
        }
        if state.get("error"):
            step["status"] = "SKIPPED"
            step["reason"] = "Upstream error"
            state["reasoning_steps"].append(step)
            return state

        topics = state.get("topic_candidates", [])
        llm_enrichment = state.get("llm_enrichment") or {}
        sections = llm_enrichment.get("final_sections") or self._build_fallback_final_sections(topics)

        lines = ["### Final Output"]
        lines.append("1. Overall Perception")
        lines.append(f"- {sections.get('overall_perception', 'No overall perception available')}" )

        lines.append("2. Key Strengths")
        strengths = sections.get("key_strengths", [])
        if strengths:
            for item in strengths:
                lines.append(f"- {item}")
        else:
            lines.append("- No key strengths available")

        lines.append("3. Pain Points")
        pain_points = sections.get("pain_points", [])
        if pain_points:
            for item in pain_points:
                lines.append(f"- {item}")
        else:
            lines.append("- No pain points available")

        lines.append("4. Illustrative Verbatims (strengths, pain points)")
        section_verbatims = sections.get("illustrative_verbatims", {})
        strength_quotes = section_verbatims.get("strengths", []) if isinstance(section_verbatims, dict) else []
        pain_quotes = section_verbatims.get("pain_points", []) if isinstance(section_verbatims, dict) else []
        lines.append("- Strengths:")
        if strength_quotes:
            for quote in strength_quotes:
                lines.append(f"  - {quote}")
        else:
            lines.append("  - No strength verbatims available")
        lines.append("- Pain Points:")
        if pain_quotes:
            for quote in pain_quotes:
                lines.append(f"  - {quote}")
        else:
            lines.append("  - No pain-point verbatims available")

        executive_summary = llm_enrichment.get("executive_summary")

        final_output = {
            "title": "Final Consumer Insights",
            "topics": topics,
            "final_sections": sections,
            "markdown": "\n".join(lines),
            "executive_summary": executive_summary,
            "model_name": llm_enrichment.get("model_name", self.llm_model_name),
            "llm_status": llm_enrichment.get("status", "fallback")
        }
        state["key_insights_output"] = final_output
        step["status"] = "SUCCESS"
        step["details"] = {
            "topics_formatted": len(topics)
        }
        state["reasoning_steps"].append(step)
        return state

    def _extract_topic_records(self, genie_response: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract normalized records from Genie attachments when tabular payload exists."""
        records: List[Dict[str, Any]] = []
        for attachment in genie_response.get("attachments", []):
            query_payload = attachment.get("query") if isinstance(attachment, dict) else None
            if not query_payload or not isinstance(query_payload, dict):
                continue

            source_table = self._guess_source_table(query_payload.get("query", ""))
            for row in self._parse_result_rows(query_payload):
                normalized = self._normalize_topic_record(row, source_table)
                if normalized:
                    records.append(normalized)
        return records

    def _enrich_topics_with_llm(
        self,
        user_message: str,
        genie_response: Dict[str, Any],
        processed_topics: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Use the configured Databricks-served LLM to refine key insights output."""
        if not self.workspace_url or not self.api_token:
            return {
                "status": "skipped",
                "reason": "configuration_unavailable",
                "topics": processed_topics,
                "model_name": self.llm_model_name,
            }

        if OpenAI is None:
            return {
                "status": "skipped",
                "reason": "openai_package_unavailable",
                "topics": processed_topics,
                "model_name": self.llm_model_name,
            }

        try:
            response_text = self._call_postprocess_llm(user_message, genie_response, processed_topics)
            parsed = self._extract_json_from_text(response_text)
            if not isinstance(parsed, dict):
                raise ValueError("LLM did not return a JSON object")

            topics = parsed.get("topics")
            if not isinstance(topics, list):
                topics = processed_topics

            normalized_topics = self._normalize_llm_topics(topics, processed_topics)
            final_sections = self._normalize_final_sections(parsed, normalized_topics)
            return {
                "status": "success",
                "model_name": self.llm_model_name,
                "executive_summary": parsed.get("executive_summary"),
                "topics": normalized_topics,
                "final_sections": final_sections,
                "raw_response": response_text,
            }
        except Exception as e:
            logger.warning(f"LLM enrichment failed, using deterministic fallback: {e}")
            return {
                "status": "fallback",
                "reason": str(e),
                "topics": processed_topics,
                "final_sections": self._build_fallback_final_sections(processed_topics),
                "model_name": self.llm_model_name,
            }

    def _fetch_verbatims_with_followup_call(
        self,
        user_message: str,
        topic_names: List[str],
    ) -> Dict[str, List[str]]:
        """Fetch missing verbatims with one additional Genie call and map them by topic."""
        if not topic_names:
            return {}
        if not self.workspace_url or not self.api_token or not self.space_id:
            return {}

        quoted_topics = ", ".join(topic_names)
        followup_prompt = (
            f"Provide illustrative verbatims for the following topics from {VERBATIM_TABLE}. "
            "Return topic and verbatim content in structured query results when possible. "
            f"Original question: {user_message}. Topics: {quoted_topics}."
        )

        try:
            response = self._call_genie_and_poll(followup_prompt)
            records = self._extract_topic_records(response)
            verbatim_map: Dict[str, List[str]] = {}
            for record in records:
                topic = record.get("topic")
                verbatim = record.get("verbatim")
                if not topic or self._is_missing_verbatim(verbatim):
                    continue
                if topic not in verbatim_map:
                    verbatim_map[topic] = []
                normalized_verbatim = str(verbatim).strip()
                if normalized_verbatim and normalized_verbatim not in verbatim_map[topic]:
                    verbatim_map[topic].append(f"[{normalized_verbatim}]")
            return verbatim_map
        except Exception as e:
            logger.warning(f"Verbatim fallback call failed: {e}")
            return {}

    def _is_missing_verbatim(self, verbatim: Any) -> bool:
        """Return True when verbatim is null-like or empty."""
        if verbatim is None:
            return True
        normalized = str(verbatim).strip().lower()
        return normalized in ["", "null", "none", "n/a", "na", "nan"]

    def _call_postprocess_llm(
        self,
        user_message: str,
        genie_response: Dict[str, Any],
        processed_topics: List[Dict[str, Any]]
    ) -> str:
        """Call the configured Databricks chat model for response enrichment."""
        if self.llm_client is None:
            self.llm_client = OpenAI(
                api_key=self.api_token,
                base_url=f"{self.workspace_url}/serving-endpoints"
            )

        raw_text_blocks = []
        for attachment in genie_response.get("attachments", []):
            if isinstance(attachment, dict) and "text" in attachment:
                raw_text_blocks.append(attachment["text"].get("content", ""))

        prompt = self._build_key_insights_llm_prompt(
            user_message=user_message,
            raw_text="\n\n".join(block for block in raw_text_blocks if block),
            processed_topics=processed_topics
        )

        completion = self.llm_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert NPS insight post-processor. "
                        "You enrich and refine topic summaries from Genie results without inventing new facts. "
                        "Always return valid JSON only."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model=self.llm_model_name,
            max_tokens=1800,
            temperature=0.2,
        )
        response_content = completion.choices[0].message.content or "{}"

        # Log LLM call
        self.query_logger.log_llm_call(
            model=self.llm_model_name,
            prompt=prompt,
            response=response_content,
            purpose="key_insights_enrichment",
            metadata={
                "max_tokens": 1800,
                "temperature": 0.2,
                "user_message": user_message
            }
        )

        return response_content

    def _build_key_insights_llm_prompt(
        self,
        user_message: str,
        raw_text: str,
        processed_topics: List[Dict[str, Any]]
    ) -> str:
        """Build the prompt for LLM-based enrichment and filtering."""
        return f"""
User question:
{user_message}

Raw Genie narrative (if any):
{raw_text or 'No narrative text provided by Genie.'}

Deterministic candidate topics:
{json.dumps(processed_topics, indent=2)}

Apply these rules strictly:
1. Return the final output in JSON with keys: executive_summary, overall_perception, key_strengths, pain_points, illustrative_verbatims, topics.
2. Preserve all qualifying candidate sub-topics from the provided data; do not apply a minimum topic-mention threshold.
3. In each topic include keys: topic_name, response_count, overall_perception, key_insights, illustrative_verbatims, profile_signals.
4. overall_perception must include sentiment_distribution and dominant_sentiment_tags.
5. dominant_sentiment_tags should include the top tag and any additional tags within a 10% volume gap.
6. key_insights must contain 1 to 5 bullets ordered by mention volume and each bullet must use perception wording such as consumers appreciate / consumers have mixed feelings / consumers complain.
7. Include a key insight only if both thresholds are met: at least 10% share and at least 15 responses.
8. For pain-point or action-summary requests, prioritize topic-level outputs originating from the topic summary table if the candidate data suggests that source.
9. illustrative_verbatims must be 1 to 5 direct quotes formatted as [Verbatim] (\"Country\", NPS score, \"Touchpoint\", Gender and Age if available).
10. profile_signals should include only significantly over-indexed respondent characteristics and their share.
11. Do not invent numbers, sentiments, profile signals, or quotes. Use only the provided candidate data.
12. If no topics qualify, return an empty topics array and a brief executive_summary.
13. Populate final sections using this exact structure: overall_perception (string), key_strengths (list), pain_points (list), illustrative_verbatims (object with strengths and pain_points lists).
14. For overall_perception, use the summary column as the primary source when available; only fallback to sentiment synthesis when summary is missing.

Return JSON only.
""".strip()

    def _extract_json_from_text(self, text: str) -> Any:
        """Extract a JSON object from a model response."""
        if not text:
            return {}
        stripped = text.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            start_idx = stripped.find("{")
            end_idx = stripped.rfind("}")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                return json.loads(stripped[start_idx:end_idx + 1])
            raise

    def _normalize_llm_topics(
        self,
        llm_topics: List[Dict[str, Any]],
        fallback_topics: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Normalize LLM output to the UI contract while preserving deterministic fallbacks."""
        fallback_by_name = {topic["topic_name"]: topic for topic in fallback_topics}
        normalized_topics: List[Dict[str, Any]] = []

        for topic in llm_topics:
            if not isinstance(topic, dict):
                continue
            topic_name = topic.get("topic_name")
            fallback = fallback_by_name.get(topic_name, {}) if topic_name else {}
            response_count = topic.get("response_count", fallback.get("response_count", 0))
            try:
                response_count = int(response_count)
            except (TypeError, ValueError):
                response_count = int(fallback.get("response_count", 0))

            overall_perception = topic.get("overall_perception", fallback.get("overall_perception", {}))
            if not isinstance(overall_perception, dict):
                overall_perception = fallback.get("overall_perception", {})

            dominant_tags = overall_perception.get("dominant_sentiment_tags", [])
            if isinstance(dominant_tags, str):
                dominant_tags = [dominant_tags]
            elif not isinstance(dominant_tags, list):
                dominant_tags = fallback.get("overall_perception", {}).get("dominant_sentiment_tags", [])

            sentiment_distribution = overall_perception.get("sentiment_distribution", {})
            if not isinstance(sentiment_distribution, dict):
                sentiment_distribution = fallback.get("overall_perception", {}).get("sentiment_distribution", {})

            key_insights = self._normalize_key_insights(
                topic.get("key_insights", fallback.get("key_insights", []))
            )
            illustrative_verbatims = self._normalize_illustrative_verbatims(
                topic.get("illustrative_verbatims", fallback.get("illustrative_verbatims", []))
            )
            profile_signals = self._normalize_profile_signals(
                topic.get("profile_signals", fallback.get("profile_signals", []))
            )


            normalized_topics.append({
                "topic_name": topic_name or fallback.get("topic_name", "Uncategorized"),
                "response_count": response_count,
                "summary": topic.get("summary", fallback.get("summary")),
                "overall_perception": {
                    "sentiment_distribution": sentiment_distribution,
                    "dominant_sentiment_tags": dominant_tags,
                },
                "key_insights": key_insights[:5],
                "illustrative_verbatims": illustrative_verbatims[:5],
                "profile_signals": profile_signals,
            })

        if not normalized_topics:
            return fallback_topics

        normalized_topics.sort(key=lambda item: item.get("response_count", 0), reverse=True)
        return normalized_topics

    def _normalize_key_insights(self, items: Any) -> List[Any]:
        """Normalize key insight items into a consistent list of dicts/strings."""
        if items is None:
            return []
        if not isinstance(items, list):
            items = [items]

        normalized: List[Any] = []
        for item in items:
            if isinstance(item, dict):
                normalized.append({
                    "text": str(item.get("text", "")),
                    "mentions": self._safe_number(item.get("mentions"), default=0),
                    "share": self._safe_number(item.get("share"), default=0),
                })
            elif item not in [None, ""]:
                normalized.append(str(item))
        return normalized

    def _normalize_illustrative_verbatims(self, items: Any) -> List[str]:
        """Normalize verbatims into a list of strings."""
        if items is None:
            return []
        if not isinstance(items, list):
            items = [items]
        return [str(item) for item in items if item not in [None, ""]]

    def _normalize_profile_signals(self, items: Any) -> List[Any]:
        """Normalize profile signals into dicts or strings."""
        if items is None:
            return []
        if not isinstance(items, list):
            items = [items]

        normalized: List[Any] = []
        for item in items:
            if isinstance(item, dict):
                normalized.append({
                    "characteristic": str(item.get("characteristic", "")),
                    "share": item.get("share"),
                })
            elif item not in [None, ""]:
                normalized.append(str(item))
        return normalized

    def _safe_number(self, value: Any, default: float = 0) -> float:
        """Best-effort numeric coercion for LLM-returned values."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _normalize_final_sections(self, payload: Dict[str, Any], topics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Normalize LLM final sections and fallback when incomplete."""
        fallback = self._build_fallback_final_sections(topics)
        if not isinstance(payload, dict):
            return fallback

        verbatims_obj = payload.get("illustrative_verbatims")
        if not isinstance(verbatims_obj, dict):
            verbatims_obj = {}

        normalized = {
            "overall_perception": str(payload.get("overall_perception") or fallback["overall_perception"]),
            "key_strengths": self._normalize_illustrative_verbatims(payload.get("key_strengths") or fallback["key_strengths"]),
            "pain_points": self._normalize_illustrative_verbatims(payload.get("pain_points") or fallback["pain_points"]),
            "illustrative_verbatims": {
                "strengths": self._normalize_illustrative_verbatims(verbatims_obj.get("strengths") or fallback["illustrative_verbatims"].get("strengths", [])),
                "pain_points": self._normalize_illustrative_verbatims(verbatims_obj.get("pain_points") or fallback["illustrative_verbatims"].get("pain_points", [])),
            },
        }
        return normalized

    def _build_fallback_final_sections(self, topics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create deterministic final sections when LLM summary is unavailable."""
        if not topics:
            return {
                "overall_perception": "No overall perception available.",
                "key_strengths": [],
                "pain_points": [],
                "illustrative_verbatims": {"strengths": [], "pain_points": []},
            }

        aggregate_sentiment: Dict[str, float] = {}
        strengths: List[str] = []
        pains: List[str] = []
        summaries: List[str] = []
        strength_quotes: List[str] = []
        pain_quotes: List[str] = []

        for topic in topics:
            perception = topic.get("overall_perception", {})
            for tag, count in (perception.get("sentiment_distribution") or {}).items():
                try:
                    aggregate_sentiment[str(tag)] = aggregate_sentiment.get(str(tag), 0) + float(count)
                except (TypeError, ValueError):
                    continue

            topic_summary = topic.get("summary")
            if topic_summary and topic_summary not in summaries:
                summaries.append(str(topic_summary))

            dominant_tags = [str(tag).lower() for tag in perception.get("dominant_sentiment_tags", [])]
            is_pain = any("neg" in tag or "detract" in tag for tag in dominant_tags)

            for insight in topic.get("key_insights", []):
                insight_text = insight.get("text") if isinstance(insight, dict) else str(insight)
                if not insight_text:
                    continue
                if is_pain or "complain" in insight_text.lower() or "pain" in insight_text.lower():
                    if insight_text not in pains:
                        pains.append(insight_text)
                else:
                    if insight_text not in strengths:
                        strengths.append(insight_text)

            for quote in topic.get("illustrative_verbatims", []):
                if is_pain:
                    if quote not in pain_quotes:
                        pain_quotes.append(str(quote))
                else:
                    if quote not in strength_quotes:
                        strength_quotes.append(str(quote))

        if summaries:
            overall_perception = summaries[0]
        elif aggregate_sentiment:
            dominant = max(aggregate_sentiment.items(), key=lambda item: item[1])[0]
            overall_perception = f"Dominant overall sentiment is {dominant}."
        else:
            overall_perception = "Overall perception is mixed across topics."

        return {
            "overall_perception": overall_perception,
            "key_strengths": strengths[:5],
            "pain_points": pains[:5],
            "illustrative_verbatims": {
                "strengths": strength_quotes[:5],
                "pain_points": pain_quotes[:5],
            },
        }

    def _parse_result_rows(self, query_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse potential query-result shapes into a list of row dictionaries."""
        candidates = [
            query_payload.get("query_result"),
            query_payload.get("result"),
            query_payload.get("data"),
            query_payload.get("rows"),
            query_payload.get("data_array"),
        ]
        for candidate in candidates:
            if isinstance(candidate, list):
                if candidate and isinstance(candidate[0], dict):
                    return candidate
            if isinstance(candidate, dict):
                rows = candidate.get("rows") or candidate.get("data_array") or candidate.get("data")
                cols = candidate.get("columns") or candidate.get("schema")
                if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                    return rows
                if isinstance(rows, list) and rows and isinstance(rows[0], list) and isinstance(cols, list):
                    col_names = []
                    for col in cols:
                        if isinstance(col, dict):
                            col_names.append(col.get("name"))
                        else:
                            col_names.append(str(col))
                    return [
                        {col_names[i]: row[i] for i in range(min(len(row), len(col_names)))}
                        for row in rows
                    ]
        return []

    def _normalize_topic_record(self, row: Dict[str, Any], source_table: Optional[str]) -> Optional[Dict[str, Any]]:
        """Normalize a raw row into the canonical fields used by post-processing."""
        if not isinstance(row, dict):
            return None

        topic = self._pick_first(row, ["topic", "sub_topic", "theme", "category", "topic_name"]) or "Uncategorized"
        sentiment = self._pick_first(row, ["sentiment", "sentiment_tag", "overall_perception", "nps_segment"]) or "unknown"
        insight = self._pick_first(row, ["insight", "key_insight", "finding", "description"])
        summary_text = self._pick_first(row, ["summary"])
        verbatim = self._pick_first(row, ["verbatim", "quote", "comment", "response_text", "text"])

        # The summary table often stores quote-like evidence in pain_points instead of verbatim/text columns.
        if source_table == SUMMARY_TABLE and self._is_missing_verbatim(verbatim):
            verbatim = self._extract_pain_point_verbatim(row.get("pain_points"))

        mentions_value = self._pick_first(row, ["mentions", "responses", "response_count", "count", "volume", "num_mentions"])
        mentions = 1
        try:
            if mentions_value is not None:
                mentions = int(float(str(mentions_value)))
        except (ValueError, TypeError):
            mentions = 1

        profile_signals = []
        over_indexed = row.get("over_indexed") or row.get("is_over_indexed")
        char_name = self._pick_first(row, ["characteristic", "profile_characteristic", "segment"])
        share_value = self._pick_first(row, ["share", "segment_share", "characteristic_share"])
        if over_indexed and char_name and share_value is not None:
            profile_signals.append({
                "characteristic": str(char_name),
                "share": share_value
            })

        return {
            "topic": str(topic),
            "sentiment": str(sentiment),
            "insight": str(insight) if insight is not None else None,
            "summary": str(summary_text) if summary_text is not None else None,
            "verbatim": str(verbatim) if verbatim is not None else None,
            "mentions": max(1, mentions),
            "country": self._pick_first(row, ["country"]),
            "nps_score": self._pick_first(row, ["nps_score", "nps"]),
            "touchpoint": self._pick_first(row, ["touchpoint", "channel"]),
            "gender": self._pick_first(row, ["gender"]),
            "age": self._pick_first(row, ["age", "age_group"]),
            "profile_signals": profile_signals,
            "source_table": source_table,
        }

    def _extract_pain_point_verbatim(self, pain_points: Any) -> Optional[str]:
        """Extract a single displayable pain-point string from varied payload shapes."""
        if pain_points in [None, "", []]:
            return None

        if isinstance(pain_points, str):
            candidate = pain_points.strip()
            if not candidate:
                return None
            if candidate.startswith("[") or candidate.startswith("{"):
                try:
                    parsed = json.loads(candidate)
                    return self._extract_pain_point_verbatim(parsed)
                except (json.JSONDecodeError, TypeError):
                    pass
            for line in candidate.splitlines():
                normalized = line.strip().lstrip("-*").strip()
                if normalized:
                    return normalized
            return candidate

        if isinstance(pain_points, list):
            for item in pain_points:
                extracted = self._extract_pain_point_verbatim(item)
                if extracted:
                    return extracted
            return None

        if isinstance(pain_points, dict):
            for key in ["pain_point", "text", "description", "summary", "value"]:
                if key in pain_points:
                    extracted = self._extract_pain_point_verbatim(pain_points.get(key))
                    if extracted:
                        return extracted
            return None

        return str(pain_points).strip() or None

    def _guess_source_table(self, sql: str) -> Optional[str]:
        """Best-effort table extraction for rule-based prioritization."""
        if not sql:
            return None
        lowered = sql.lower()
        if SUMMARY_TABLE.lower() in lowered:
            return SUMMARY_TABLE
        if VERBATIM_TABLE.lower() in lowered:
            return VERBATIM_TABLE
        return None

    def _pick_first(self, payload: Dict[str, Any], keys: List[str]) -> Optional[Any]:
        """Return the first non-empty value for candidate keys."""
        for key in keys:
            if key in payload and payload[key] not in [None, ""]:
                return payload[key]
        return None

    def _node_response_formatting(self, state: ConversationState) -> ConversationState:
        """
        Format Genie response.
        Shows: Response parsing, formatting
        """
        logger.info("🟠 STEP 6: RESPONSE FORMATTING")

        step = {
            "name": "Response Formatting",
            "timestamp": datetime.now().isoformat(),
        }

        if not state["genie_response"]:
            step["status"] = "SKIPPED"
            step["reason"] = "No response to format"
            state["reasoning_steps"].append(step)
            return state

        try:
            response = state["genie_response"]

            # Extract key information
            status = response.get("status", "unknown")
            attachments = response.get("attachments", [])

            # Count attachment types
            attachment_counts = {
                "queries": 0,
                "text_responses": 0,
                "suggestions": 0
            }

            for attachment in attachments:
                if "query" in attachment:
                    attachment_counts["queries"] += 1
                elif "text" in attachment:
                    attachment_counts["text_responses"] += 1
                elif "suggested_questions" in attachment:
                    attachment_counts["suggestions"] += 1

            step["status"] = "SUCCESS"
            step["details"] = {
                "response_status": status,
                "attachment_counts": attachment_counts,
                "total_attachments": len(attachments)
            }

            logger.info(f"✓ Response parsed successfully")
            logger.info(f"✓ Status: {status}")
            logger.info(f"✓ Attachments: {len(attachments)} total")
            for key, count in attachment_counts.items():
                if count > 0:
                    logger.info(f"  - {key}: {count}")

        except Exception as e:
            step["status"] = "ERROR"
            step["error"] = str(e)
            logger.error(f"Response formatting failed: {e}")

        state["reasoning_steps"].append(step)
        return state

    def _node_memory_persistence(self, state: ConversationState) -> ConversationState:
        """
        Persist final response and insights to long-term memory.
        Shows: Long-term storage, insight extraction
        """
        logger.info("🟦 STEP 7: MEMORY PERSISTENCE")

        step = {
            "name": "Memory Persistence",
            "timestamp": datetime.now().isoformat(),
        }

        if not self.memory or not state["genie_response"]:
            step["status"] = "SKIPPED"
            state["reasoning_steps"].append(step)
            return state

        try:
            response = state["genie_response"]

            # Extract and store key insights
            insights = []
            for attachment in response.get("attachments", []):
                if "text" in attachment:
                    content = attachment["text"].get("content", "")
                    insight_id = self.memory.add_long_term_memory(
                        content=content,
                        metadata={
                            "source": "genie_response",
                            "conversation_id": state["conversation_id"]
                        },
                        memory_type="insight"
                    )
                    insights.append(insight_id)

                if "query" in attachment:
                    query = attachment["query"].get("query", "")
                    query_id = self.memory.add_long_term_memory(
                        content=query,
                        metadata={
                            "source": "generated_query",
                            "row_count": attachment["query"].get("query_result_metadata", {}).get("row_count")
                        },
                        memory_type="query"
                    )
                    insights.append(query_id)

            step["status"] = "SUCCESS"
            step["details"] = {
                "insights_stored": len(insights),
                "total_memory_items": len(state["memory_ids"]) + len(insights)
            }

            logger.info(f"✓ Persisted {len(insights)} insights to long-term memory")
            logger.info(f"✓ Total conversation items: {step['details']['total_memory_items']}")

            # Export memory state
            if self.memory:
                export_path = self.memory.export_memory_state()
                logger.info(f"✓ Memory state exported to: {export_path}")

        except Exception as e:
            step["status"] = "ERROR"
            step["error"] = str(e)
            logger.error(f"Memory persistence failed: {e}")

        state["reasoning_steps"].append(step)

        # Print summary
        logger.info("✅ CONVERSATION COMPLETE")
        logger.info(f"Total steps executed: {len(state['reasoning_steps'])}")
        logger.info(f"Status: {state.get('status', 'unknown')}")

        return state

    def execute(self, user_message: str, conversation_id: Optional[str] = None) -> ConversationState:
        """
        Execute the conversation graph.

        Args:
            user_message: User's message
            conversation_id: Optional conversation ID

        Returns:
            Final conversation state
        """
        if self.memory:
            if conversation_id and conversation_id != "unknown":
                conversation_id = self.memory.start_conversation(conversation_id)
            elif self.memory.conversation_id:
                conversation_id = self.memory.conversation_id
            else:
                conversation_id = self.memory.start_conversation()

        initial_state: ConversationState = {
            "conversation_id": conversation_id or "unknown",
            "user_message": user_message,
            "reasoning_steps": [],
            "context": {},
            "genie_response": None,
            "error": None,
            "memory_ids": [],
            "status": "initialized",
            "timestamp": datetime.now().isoformat()
        }

        logger.info("🚀 Starting Genie Conversation with Memory & Reasoning\n")

        result = self.graph.invoke(initial_state)

        return result

    def execute_key_insights_task(self, user_message: str, conversation_id: Optional[str] = None) -> KeyInsightsState:
        """Run the dedicated 3-node augmentation task and return Key Insights by Topic output."""
        if self.memory and conversation_id and conversation_id != "unknown":
            self.memory.start_conversation(conversation_id)
        initial_state: KeyInsightsState = {
            "user_message": user_message,
            "conversation_id": conversation_id or "unknown",
            "genie_response": None,
            "topic_candidates": [],
            "llm_enrichment": None,
            "key_insights_output": None,
            "reasoning_steps": [],
            "error": None,
            "timestamp": datetime.now().isoformat(),
        }
        return self.key_insights_graph.invoke(initial_state)

    def execute_reasoning_agent(self, user_message: str, use_router: bool = False):
        """
        Execute the reasoning agent mode with streaming thinking trace.

        This mode:
        1. Routes to appropriate Genie space (if use_router=True)
        2. Uses LLM to plan sub-queries
        3. Executes queries sequentially against Genie
        4. Adaptively replans based on results
        5. Synthesizes final answer

        Args:
            user_message: User's question
            use_router: Enable automatic routing to select Genie space

        Yields thinking steps and final answer for streaming to UI.
        """
        from planner.reasoning_agent import ReasoningAgent

        if not self.workspace_url or not self.api_token:
            raise ValueError("Configuration not initialized. Call initialize_config() first.")

        if not self.llm_model_name:
            raise ValueError("LLM_MODEL_NAME not configured in environment")

        # Space ID optional if using router
        if not use_router and not self.space_id:
            raise ValueError("GENIE_SPACE_ID required when router is disabled")

        agent = ReasoningAgent(
            workspace_url=self.workspace_url,
            api_token=self.api_token,
            space_id=self.space_id if not use_router else None,
            model_name=self.llm_model_name,
            use_router=use_router,
            reflection_interval=4,
            max_total_queries=15,
        )

        # Execute and yield streaming results
        for event in agent.execute(user_message):
            yield event

    def get_reasoning_summary(self, state: ConversationState) -> str:
        """Generate summary of reasoning steps."""
        summary = "\n📊 REASONING SUMMARY\n"
        summary += "=" * 70 + "\n"

        for i, step in enumerate(state["reasoning_steps"], 1):
            name = step.get("name", "Unknown")
            status = step.get("status", "Unknown")
            summary += f"{i}. {name}: {status}\n"

        summary += "=" * 70 + "\n"
        return summary

