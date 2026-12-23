"""
LLM-based query planner with instruction-driven decomposition.
Uses the configured MLflow endpoint to generate and refine query plans.
"""

import json
import logging
from typing import List, Optional, Dict, Any
from openai import OpenAI

from .schemas import PlannedQuery, ReflectionResult, GenieResult
from .prompts import (
    build_planner_prompt,
    build_reflection_prompt,
    build_synthesis_prompt,
    default_prompts,
)

logger = logging.getLogger(__name__)


class LLMPlanner:
    """LLM-based query planner and synthesizer."""

    def __init__(
        self,
        workspace_url: str,
        api_token: str,
        model_name: str,
        instructions: Optional[str] = None,
        domain_name: Optional[str] = None,
        max_tokens: int = 2000,
        temperature: float = 0.2,
    ):
        """
        Initialize LLM planner.

        Args:
            workspace_url: Databricks workspace URL
            api_token: Databricks API token
            model_name: MLflow model endpoint name
            instructions: Domain-specific instructions (uses default if None)
            domain_name: Domain name for context (e.g., "Analytics")
            max_tokens: Maximum tokens for LLM response
            temperature: LLM temperature
        """
        self.workspace_url = workspace_url
        self.api_token = api_token
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature

        # Build prompts with provided or default instructions
        if instructions:
            self.planner_prompt = build_planner_prompt(instructions, domain_name)
            self.reflection_prompt = build_reflection_prompt(instructions, domain_name)
            self.synthesis_prompt = build_synthesis_prompt(instructions, domain_name)
        else:
            # Use default prompts (first enabled space, or generic)
            self.planner_prompt, self.reflection_prompt, self.synthesis_prompt = default_prompts()

        self.client = OpenAI(
            api_key=api_token,
            base_url=f"{workspace_url}/serving-endpoints"
        )

        logger.info(f"LLMPlanner initialized with model: {model_name}, domain: {domain_name or 'default'}")

    def plan(self, user_question: str, retry_on_parse_error: bool = True) -> List[PlannedQuery]:
        """
        Generate initial query plan from user question.

        Args:
            user_question: User's natural language question
            retry_on_parse_error: Whether to retry once if JSON parsing fails

        Returns:
            List of PlannedQuery objects

        Raises:
            ValueError: If plan generation or parsing fails after retries
        """
        messages = [
            {"role": "system", "content": self.planner_prompt},
            {"role": "user", "content": user_question}
        ]

        try:
            response = self._call_llm(messages)
            queries = self._parse_planned_queries(response)
            logger.info(f"Generated plan with {len(queries)} queries")
            return queries

        except (json.JSONDecodeError, ValueError) as e:
            if retry_on_parse_error:
                logger.warning(f"Plan parsing failed, retrying with fix prompt: {e}")
                return self._retry_with_fix(messages, response, str(e))
            raise ValueError(f"Failed to parse plan: {e}")

    def reflect(
        self,
        user_question: str,
        results_so_far: List[GenieResult],
        retry_on_parse_error: bool = True
    ) -> ReflectionResult:
        """
        Reflect on results gathered so far and decide if more queries needed.

        Args:
            user_question: Original user question
            results_so_far: Genie results collected so far
            retry_on_parse_error: Whether to retry once if JSON parsing fails

        Returns:
            ReflectionResult with need_more flag and optional new queries
        """
        results_summary = self._format_results_for_reflection(results_so_far)

        messages = [
            {"role": "system", "content": self.reflection_prompt},
            {"role": "user", "content": f"""Original question: {user_question}

Results gathered so far:
{results_summary}

Do we need more queries to fully answer the question?"""}
        ]

        try:
            response = self._call_llm(messages)
            reflection = self._parse_reflection_result(response)
            logger.info(f"Reflection: need_more={reflection.need_more}, reasoning={reflection.reasoning}")
            return reflection

        except (json.JSONDecodeError, ValueError) as e:
            if retry_on_parse_error:
                logger.warning(f"Reflection parsing failed, retrying: {e}")
                return self._retry_reflection_with_fix(messages, response, str(e))
            raise ValueError(f"Failed to parse reflection: {e}")

    def synthesize(self, user_question: str, all_results: List[GenieResult]) -> str:
        """
        Synthesize final answer from all gathered results.

        Args:
            user_question: Original user question
            all_results: All Genie results

        Returns:
            Formatted final answer as markdown string
        """
        results_detail = self._format_results_for_synthesis(all_results)

        messages = [
            {"role": "system", "content": self.synthesis_prompt},
            {"role": "user", "content": f"""User question: {user_question}

All query results:
{results_detail}

Please synthesize a final answer following the output structure rules defined in the instructions."""}
        ]

        response = self._call_llm(messages, max_tokens=3000)
        logger.info(f"Synthesized final answer ({len(response)} chars)")
        return response

    def _call_llm(self, messages: List[Dict[str, str]], max_tokens: Optional[int] = None) -> str:
        """Call the LLM and return response text."""
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature,
        )
        return completion.choices[0].message.content or ""

    def _parse_planned_queries(self, response: str) -> List[PlannedQuery]:
        """Parse JSON array of planned queries."""
        # Extract JSON if wrapped in markdown code blocks
        response = response.strip()
        if response.startswith("```"):
            lines = response.split("\n")
            response = "\n".join(lines[1:-1]) if len(lines) > 2 else response

        parsed = json.loads(response)

        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array of queries")

        return [PlannedQuery(**q) for q in parsed]

    def _parse_reflection_result(self, response: str) -> ReflectionResult:
        """Parse reflection JSON result."""
        response = response.strip()
        if response.startswith("```"):
            lines = response.split("\n")
            response = "\n".join(lines[1:-1]) if len(lines) > 2 else response

        parsed = json.loads(response)
        return ReflectionResult(**parsed)

    def _retry_with_fix(self, messages: List[Dict[str, str]], bad_response: str, error: str) -> List[PlannedQuery]:
        """Retry plan generation with error feedback."""
        messages.append({"role": "assistant", "content": bad_response})
        messages.append({
            "role": "user",
            "content": f"That JSON was invalid: {error}. Please fix it and return ONLY valid JSON array."
        })

        fixed_response = self._call_llm(messages)
        return self._parse_planned_queries(fixed_response)

    def _retry_reflection_with_fix(self, messages: List[Dict[str, str]], bad_response: str, error: str) -> ReflectionResult:
        """Retry reflection with error feedback."""
        messages.append({"role": "assistant", "content": bad_response})
        messages.append({
            "role": "user",
            "content": f"That JSON was invalid: {error}. Please fix it and return ONLY valid JSON object."
        })

        fixed_response = self._call_llm(messages)
        return self._parse_reflection_result(fixed_response)

    def _format_results_for_reflection(self, results: List[GenieResult]) -> str:
        """Format results summary for reflection prompt."""
        lines = []
        for r in results:
            lines.append(f"- {r.title}: {r.status}, {len(r.rows)} rows")
            if r.error:
                lines.append(f"  Error: {r.error}")
        return "\n".join(lines)

    def _format_results_for_synthesis(self, results: List[GenieResult]) -> str:
        """Format detailed results for synthesis prompt."""
        lines = []
        for r in results:
            lines.append(f"\n## {r.title}\n")
            lines.append(f"**Status:** {r.status}")
            if r.sql:
                lines.append(f"**SQL:**\n```sql\n{r.sql}\n```")
            if r.rows:
                # Include up to 50 rows as markdown table
                lines.append(f"**Results:** {len(r.rows)} rows")
                if len(r.rows) > 0:
                    # Sample first 50 rows
                    sample = r.rows[:50]
                    keys = list(sample[0].keys()) if sample else []
                    lines.append("\n| " + " | ".join(keys) + " |")
                    lines.append("| " + " | ".join(["---"] * len(keys)) + " |")
                    for row in sample:
                        values = [str(row.get(k, "")) for k in keys]
                        lines.append("| " + " | ".join(values) + " |")
            if r.error:
                lines.append(f"**Error:** {r.error}")
        return "\n".join(lines)
