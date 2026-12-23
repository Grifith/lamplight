"""
Router Classifier - LLM-based routing to select appropriate Genie space.

Routes incoming questions to the most appropriate Genie space based on
content analysis and space descriptions.
"""

import json
import logging
from typing import Optional, List, Dict
from openai import OpenAI

from .space_registry import SpaceRegistry, GenieSpaceConfig

logger = logging.getLogger(__name__)


ROUTER_SYSTEM_PROMPT = """You are a query routing classifier. Your job is to analyze a user question and determine which analytics domain it belongs to.

You will be given:
1. A user question
2. A list of available analytics domains with descriptions and keywords

Return a JSON object with your routing decision:

```json
{
  "selected_space_id": "<space_id>",
  "selected_space_name": "<space_name>",
  "confidence": <0.0-1.0>,
  "reasoning": "Brief explanation of why this domain was selected"
}
```

## Routing Guidelines

1. **Match domain expertise**: Select the space whose description best matches the question topic
2. **Keyword overlap**: Consider keyword matches but prioritize semantic understanding
3. **Confidence scoring**:
   - 0.9-1.0: Very clear match, question explicitly mentions domain concepts
   - 0.7-0.9: Good match, question topic aligns with domain
   - 0.5-0.7: Moderate match, question could fit but ambiguous
   - <0.5: Poor match, use only if no better option

4. **Ambiguity handling**: If multiple domains could apply, choose the most specific one
5. **Default to primary**: If truly ambiguous or low confidence, select the first/primary space

Return ONLY valid JSON - no explanations, no markdown code blocks.
"""


class RouterClassifier:
    """LLM-based router for Genie space selection."""

    def __init__(
        self,
        workspace_url: str,
        api_token: str,
        model_name: str,
        registry: Optional[SpaceRegistry] = None,
        temperature: float = 0.1,
    ):
        """
        Initialize router classifier.

        Args:
            workspace_url: Databricks workspace URL
            api_token: Databricks API token
            model_name: MLflow model endpoint name
            registry: Space registry (uses global if None)
            temperature: LLM temperature (low for consistency)
        """
        self.workspace_url = workspace_url
        self.api_token = api_token
        self.model_name = model_name
        self.registry = registry or SpaceRegistry()
        self.temperature = temperature

        self.client = OpenAI(
            api_key=api_token,
            base_url=f"{workspace_url}/serving-endpoints"
        )

        logger.info(f"RouterClassifier initialized with model: {model_name}")

    def route(self, user_question: str, use_llm: bool = True) -> GenieSpaceConfig:
        """
        Route question to appropriate Genie space.

        Args:
            user_question: User's question
            use_llm: Whether to use LLM routing (fallback to keyword matching if False)

        Returns:
            Selected GenieSpaceConfig

        Raises:
            ValueError: If no spaces available
        """
        enabled_spaces = self.registry.list_enabled_spaces()

        if not enabled_spaces:
            raise ValueError("No enabled Genie spaces available")

        # If only one space, return it directly
        if len(enabled_spaces) == 1:
            logger.info(f"Only one space available: {enabled_spaces[0].name}")
            return enabled_spaces[0]

        # Try LLM routing
        if use_llm:
            try:
                result = self._llm_route(user_question, enabled_spaces)
                if result:
                    return result
                logger.warning("LLM routing failed, falling back to keyword matching")
            except Exception as e:
                logger.warning(f"LLM routing error: {e}, falling back to keyword matching")

        # Fallback to keyword matching
        space = self.registry.get_space_for_keywords(user_question)
        if space:
            return space

        # Ultimate fallback: first enabled space
        logger.warning("No routing match, using default space")
        return enabled_spaces[0]

    def _llm_route(
        self,
        user_question: str,
        available_spaces: List[GenieSpaceConfig]
    ) -> Optional[GenieSpaceConfig]:
        """
        Use LLM to route question to appropriate space.

        Args:
            user_question: User's question
            available_spaces: List of enabled spaces

        Returns:
            Selected space or None if routing failed
        """
        # Build space descriptions
        spaces_info = []
        for space in available_spaces:
            spaces_info.append({
                "space_id": space.space_id,
                "name": space.name,
                "description": space.description,
                "keywords": space.keywords
            })

        prompt = f"""User question: "{user_question}"

Available analytics domains:
{json.dumps(spaces_info, indent=2)}

Which domain should handle this question?"""

        messages = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]

        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=200,
                temperature=self.temperature,
            )

            response_text = completion.choices[0].message.content or ""
            result = self._parse_routing_result(response_text)

            if not result:
                return None

            # Validate and retrieve space
            space_id = result.get("selected_space_id")
            space = self.registry.get_space(space_id)

            if not space:
                logger.warning(f"LLM selected invalid space ID: {space_id}")
                return None

            confidence = result.get("confidence", 0.0)
            reasoning = result.get("reasoning", "No reasoning provided")

            logger.info(
                f"LLM routing: {space.name} "
                f"(confidence: {confidence:.2f}) - {reasoning}"
            )

            return space

        except Exception as e:
            logger.error(f"LLM routing failed: {e}")
            return None

    def _parse_routing_result(self, response_text: str) -> Optional[Dict]:
        """Parse LLM routing response."""
        response_text = response_text.strip()

        # Remove markdown code blocks if present
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            response_text = "\n".join(lines[1:-1]) if len(lines) > 2 else response_text

        try:
            parsed = json.loads(response_text)

            # Validate required fields
            required = ["selected_space_id", "confidence"]
            if not all(k in parsed for k in required):
                logger.warning(f"Missing required fields in routing response: {parsed}")
                return None

            return parsed

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse routing response: {e}")
            return None

    def route_with_fallback(
        self,
        user_question: str,
        preferred_space_id: Optional[str] = None
    ) -> GenieSpaceConfig:
        """
        Route with explicit space preference and fallback.

        Args:
            user_question: User's question
            preferred_space_id: Preferred space ID (skips routing if valid)

        Returns:
            Selected GenieSpaceConfig
        """
        # If preferred space specified and valid, use it
        if preferred_space_id:
            space = self.registry.get_space(preferred_space_id)
            if space and space.enabled:
                logger.info(f"Using preferred space: {space.name}")
                return space
            logger.warning(f"Preferred space {preferred_space_id} not found or disabled")

        # Otherwise route normally
        return self.route(user_question)
