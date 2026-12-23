"""
Pydantic schemas for the reasoning agent.
"""

from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


class PlannedQuery(BaseModel):
    """A planned Genie sub-query."""

    id: str = Field(..., description="Unique identifier for this query")
    title: str = Field(..., description="Display title (e.g., 'Summary by Segment - Recent Period')")
    genie_question: str = Field(..., description="Natural language question for Genie API")
    depends_on: List[str] = Field(default_factory=list, description="IDs of queries that must complete first")


class GenieResult(BaseModel):
    """Result from a Genie API call."""

    query_id: str = Field(..., description="ID of the PlannedQuery that produced this result")
    title: str = Field(..., description="Display title")
    conversation_id: str = Field(..., description="Genie conversation ID")
    message_id: str = Field(..., description="Genie message ID")
    status: str = Field(..., description="Final status (COMPLETED, FAILED, CANCELLED)")
    sql: Optional[str] = Field(None, description="Generated SQL query")
    rows: List[Dict[str, Any]] = Field(default_factory=list, description="Query result rows")
    schema_: Optional[List[Dict[str, Any]]] = Field(None, alias="schema", description="Result schema")
    error: Optional[str] = Field(None, description="Error message if failed")


class ThinkingStep(BaseModel):
    """A step in the thinking trace."""

    type: str = Field(..., description="Type: 'query', 'reflection', 'error', 'sql'")
    title: Optional[str] = Field(None, description="Display title for query steps")
    message: Optional[str] = Field(None, description="Message for reflection/error steps")
    query_id: Optional[str] = Field(None, description="Query ID for query steps")
    sql: Optional[str] = Field(None, description="SQL query for sql steps")
    row_count: Optional[int] = Field(None, description="Number of rows returned")


class ReflectionResult(BaseModel):
    """Result from LLM reflection on gathered results."""

    need_more: bool = Field(..., description="Whether additional queries are needed")
    new_queries: List[PlannedQuery] = Field(default_factory=list, description="Additional queries to execute")
    reasoning: str = Field(..., description="Explanation of why more queries are needed")


class FinalAnswer(BaseModel):
    """Synthesized final answer."""

    content: str = Field(..., description="Formatted final answer following structured output format")
    queries_executed: int = Field(..., description="Total number of Genie queries executed")
    total_rows: int = Field(..., description="Total rows retrieved across all queries")
