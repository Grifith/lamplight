"""
Unit tests for the reasoning agent planner module.
"""

import pytest
import json
from unittest.mock import Mock, patch, MagicMock
from planner.schemas import PlannedQuery, ReflectionResult, GenieResult, ThinkingStep, FinalAnswer
from planner.llm_planner import LLMPlanner
from planner.genie_client import GenieClient
from planner.space_registry import SpaceRegistry
from planner.reasoning_agent import ReasoningAgent


class TestSchemas:
    """Test Pydantic schema validation."""

    def test_planned_query_valid(self):
        """Test PlannedQuery with valid data."""
        query = PlannedQuery(
            id="test_1",
            title="Test Query",
            genie_question="Show me NPS data",
            depends_on=[]
        )
        assert query.id == "test_1"
        assert query.title == "Test Query"
        assert len(query.depends_on) == 0

    def test_planned_query_with_dependencies(self):
        """Test PlannedQuery with dependencies."""
        query = PlannedQuery(
            id="test_2",
            title="Dependent Query",
            genie_question="Follow-up query",
            depends_on=["test_1"]
        )
        assert query.depends_on == ["test_1"]

    def test_genie_result(self):
        """Test GenieResult schema."""
        result = GenieResult(
            query_id="test_1",
            title="Test Result",
            conversation_id="conv_123",
            message_id="msg_456",
            status="COMPLETED",
            sql="SELECT * FROM table",
            rows=[{"col1": "val1"}],
            error=None
        )
        assert result.status == "COMPLETED"
        assert len(result.rows) == 1

    def test_thinking_step(self):
        """Test ThinkingStep schema."""
        step = ThinkingStep(
            type="query",
            title="Test Query",
            query_id="test_1"
        )
        assert step.type == "query"
        assert step.title == "Test Query"

    def test_reflection_result(self):
        """Test ReflectionResult schema."""
        reflection = ReflectionResult(
            need_more=True,
            new_queries=[
                PlannedQuery(
                    id="new_1",
                    title="New Query",
                    genie_question="Additional query",
                    depends_on=[]
                )
            ],
            reasoning="Need more verbatim data"
        )
        assert reflection.need_more is True
        assert len(reflection.new_queries) == 1

    def test_final_answer(self):
        """Test FinalAnswer schema."""
        answer = FinalAnswer(
            content="Final answer text",
            queries_executed=5,
            total_rows=100
        )
        assert answer.queries_executed == 5
        assert answer.total_rows == 100


class TestLLMPlanner:
    """Test LLM planner functionality."""

    @patch('planner.llm_planner.OpenAI')
    def test_plan_generation(self, mock_openai):
        """Test successful plan generation."""
        # Mock LLM response
        mock_completion = Mock()
        mock_completion.choices = [Mock(message=Mock(content=json.dumps([
            {
                "id": "query_1",
                "title": "NPS Summary - Feb 2026",
                "genie_question": "Show NPS summary for Feb 2026",
                "depends_on": []
            }
        ])))]
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai.return_value = mock_client

        planner = LLMPlanner(
            workspace_url="https://test.databricks.com",
            api_token="test_token",
            model_name="test_model"
        )

        queries = planner.plan("Give me NPS view for Feb 2026")

        assert len(queries) == 1
        assert queries[0].id == "query_1"
        assert "Feb 2026" in queries[0].title

    @patch('planner.llm_planner.OpenAI')
    def test_plan_json_repair(self, mock_openai):
        """Test JSON repair retry on parse error."""
        # First call returns invalid JSON, second call returns valid
        mock_completion_bad = Mock()
        mock_completion_bad.choices = [Mock(message=Mock(content="invalid json"))]

        mock_completion_good = Mock()
        mock_completion_good.choices = [Mock(message=Mock(content=json.dumps([
            {
                "id": "query_1",
                "title": "Test",
                "genie_question": "Test query",
                "depends_on": []
            }
        ])))]

        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = [mock_completion_bad, mock_completion_good]
        mock_openai.return_value = mock_client

        planner = LLMPlanner(
            workspace_url="https://test.databricks.com",
            api_token="test_token",
            model_name="test_model"
        )

        queries = planner.plan("Test question")

        assert len(queries) == 1
        assert mock_client.chat.completions.create.call_count == 2

    @patch('planner.llm_planner.OpenAI')
    def test_reflection(self, mock_openai):
        """Test reflection with need_more=True."""
        mock_completion = Mock()
        mock_completion.choices = [Mock(message=Mock(content=json.dumps({
            "need_more": True,
            "new_queries": [
                {
                    "id": "additional_1",
                    "title": "Additional Query",
                    "genie_question": "Get verbatims",
                    "depends_on": []
                }
            ],
            "reasoning": "Need verbatim data to complete answer"
        })))]
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai.return_value = mock_client

        planner = LLMPlanner(
            workspace_url="https://test.databricks.com",
            api_token="test_token",
            model_name="test_model"
        )

        results = [
            GenieResult(
                query_id="q1",
                title="Test",
                conversation_id="conv",
                message_id="msg",
                status="COMPLETED",
                rows=[{"a": 1}]
            )
        ]

        reflection = planner.reflect("Original question", results)

        assert reflection.need_more is True
        assert len(reflection.new_queries) == 1


class TestGenieClient:
    """Test Genie client functionality."""

    @patch('genie_client.start_conversation')
    def test_execute_query_success(self, mock_start_conv):
        """Test successful query execution."""
        mock_start_conv.return_value = {
            "conversation_id": "conv_123",
            "message_id": "msg_456",
            "status": "COMPLETED",
            "attachments": [
                {
                    "query": {
                        "query": "SELECT * FROM table",
                        "query_result": {
                            "data_array": [{"col": "val"}]
                        }
                    }
                }
            ]
        }

        client = GenieClient(
            workspace_url="https://test.databricks.com",
            api_token="test_token",
            space_id="space_123"
        )

        result = client.execute_query("Test question")

        assert result["status"] == "COMPLETED"
        assert result["conversation_id"] == "conv_123"
        assert client.conversation_id == "conv_123"

    @patch('genie_client.start_conversation')
    def test_execute_query_timeout(self, mock_start_conv):
        """Test query timeout handling."""
        mock_start_conv.return_value = {
            "status": "timeout",
            "error": "Max retries exceeded",
            "conversation_id": "conv_123",
            "message_id": "msg_456",
            "attachments": []
        }

        client = GenieClient(
            workspace_url="https://test.databricks.com",
            api_token="test_token",
            space_id="space_123"
        )

        result = client.execute_query("Test question")

        assert "error" in result


class TestReasoningAgent:
    """Test reasoning agent orchestration."""

    @patch('planner.reasoning_agent.GenieClient')
    @patch('planner.reasoning_agent.LLMPlanner')
    def test_execute_max_queries_cap(self, mock_planner_cls, mock_genie_cls, tmp_path):
        """Test that max_total_queries cap is enforced."""
        # Mock planner to return 20 queries (exceeds cap of 15)
        mock_planner = Mock()
        mock_planner.plan.return_value = [
            PlannedQuery(
                id=f"q_{i}",
                title=f"Query {i}",
                genie_question=f"Question {i}",
                depends_on=[]
            )
            for i in range(20)
        ]
        mock_planner.synthesize.return_value = "Final answer"
        mock_planner_cls.return_value = mock_planner

        # Mock Genie client
        mock_genie = Mock()
        mock_genie.execute_query.return_value = {
            "status": "COMPLETED",
            "conversation_id": "conv",
            "message_id": "msg",
            "attachments": []
        }
        mock_genie_cls.return_value = mock_genie

        agent = ReasoningAgent(
            workspace_url="https://test.databricks.com",
            registry=SpaceRegistry(config_file=str(tmp_path / "spaces.json")),
            api_token="test_token",
            space_id="space_123",
            model_name="test_model",
            max_total_queries=15
        )

        events = list(agent.execute("Test question"))

        # Count query events (should be capped at 15)
        query_events = [e for e in events if isinstance(e, ThinkingStep) and e.type == "query"]
        assert len(query_events) <= 15

        # Should have final answer
        final_answers = [e for e in events if isinstance(e, FinalAnswer)]
        assert len(final_answers) == 1

    @patch('planner.reasoning_agent.GenieClient')
    @patch('planner.reasoning_agent.LLMPlanner')
    def test_execute_with_reflection(self, mock_planner_cls, mock_genie_cls, tmp_path):
        """Test reflection adding new queries."""
        mock_planner = Mock()

        # Initial plan with 4 queries
        mock_planner.plan.return_value = [
            PlannedQuery(id=f"q_{i}", title=f"Query {i}", genie_question=f"Q{i}", depends_on=[])
            for i in range(4)
        ]

        # Reflection adds 2 more queries
        mock_planner.reflect.return_value = ReflectionResult(
            need_more=True,
            new_queries=[
                PlannedQuery(id="q_5", title="Query 5", genie_question="Q5", depends_on=[]),
                PlannedQuery(id="q_6", title="Query 6", genie_question="Q6", depends_on=[])
            ],
            reasoning="Need more verbatims"
        )

        mock_planner.synthesize.return_value = "Final answer"
        mock_planner_cls.return_value = mock_planner

        mock_genie = Mock()
        mock_genie.execute_query.return_value = {
            "status": "COMPLETED",
            "conversation_id": "conv",
            "message_id": "msg",
            "attachments": []
        }
        mock_genie_cls.return_value = mock_genie

        agent = ReasoningAgent(
            workspace_url="https://test.databricks.com",
            registry=SpaceRegistry(config_file=str(tmp_path / "spaces.json")),
            api_token="test_token",
            space_id="space_123",
            model_name="test_model",
            reflection_interval=4
        )

        events = list(agent.execute("Test question"))

        # Should have executed 6 queries total (4 initial + 2 from reflection)
        query_events = [e for e in events if isinstance(e, ThinkingStep) and e.type == "query"]
        assert len(query_events) == 6

        # Should have reflection event
        reflection_events = [e for e in events if isinstance(e, ThinkingStep) and e.type == "reflection"]
        assert len(reflection_events) >= 1
