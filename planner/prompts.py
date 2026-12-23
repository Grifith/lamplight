"""
System prompts for the reasoning agent.
Dynamically loads instructions based on selected Genie space.
"""

from pathlib import Path
from typing import Optional, Tuple


def load_instructions_from_file(file_path: str) -> str:
    """
    Load instruction content from file.

    Args:
        file_path: Path to instruction file (absolute or relative to project root)

    Returns:
        Instruction content or placeholder if not found
    """
    instruction_path = Path(file_path)

    # Try as absolute path first
    if not instruction_path.is_absolute():
        # Try relative to project root
        project_root = Path(__file__).parent.parent
        instruction_path = project_root / file_path

    if instruction_path.exists():
        return instruction_path.read_text()

    return f"Instructions not found at: {file_path}"


def build_planner_prompt(instructions: str, domain_name: Optional[str] = None) -> str:
    """
    Build planner system prompt with given instructions.

    Args:
        instructions: Domain-specific instruction content
        domain_name: Optional domain name for context

    Returns:
        Complete planner system prompt
    """
    domain_context = f" for {domain_name}" if domain_name else ""

    return f"""You are an intelligent query planner{domain_context}. Your job is to decompose a high-level user question into multiple small, focused natural language questions for the Genie API.

## Instructions & Context

Below are the complete instructions that define the data sources, rules, and output structure for this domain. Study them carefully:

{instructions}

## Your Task

Given a user question, analyze the instructions above and create a **strict JSON array** of sub-queries following this schema:

```json
[
  {{
    "id": "unique_id",
    "title": "Descriptive Title",
    "genie_question": "Simple, natural language question for Genie",
    "depends_on": []
  }}
]
```

## Planning Strategy

1. **Study the Output Structure**: Look for any "Output Structure" or similar sections in the instructions above. These define what components are needed in the final answer. Decompose the user's question into queries that gather each required component.

2. **Identify Required Data**: Based on the instructions, determine what data sources and dimensions are available. Plan queries that extract the specific information needed.

3. **Ask simple, natural language questions**:
   - Each question should be focused on ONE specific aspect
   - Preserve any timeframes, filters, or scope from the user's question
   - Ask as you would to a human data analyst: clear, simple, conversational
   - NO SQL syntax, NO technical table names, NO implementation details
   - Let Genie handle the technical execution

4. **Determine query granularity**: Based on the instructions and the complexity of the user's question, generate 5-12 focused queries. More specific queries are better than fewer complex ones.

5. **Handle dependencies**: Set `depends_on` array only when a query genuinely needs results from another query to formulate its question. Most queries can run independently.

6. **Return ONLY valid JSON** - no explanations, no markdown code blocks, just the array.

## Key Principle

You are NOT writing SQL or technical instructions. You are decomposing a high-level question into simple, natural sub-questions that a data analyst would understand. The instructions above tell you WHAT data is available and HOW the output should be structured - use this to guide your decomposition strategy.
"""


def build_reflection_prompt(instructions: str, domain_name: Optional[str] = None) -> str:
    """
    Build reflection system prompt with given instructions.

    Args:
        instructions: Domain-specific instruction content
        domain_name: Optional domain name for context

    Returns:
        Complete reflection system prompt
    """
    domain_context = f" for {domain_name}" if domain_name else ""

    return f"""You are a reflection agent{domain_context}. Given a user's original question and the query results gathered so far, determine if additional queries are needed.

## Instructions & Context

Below are the complete instructions that define the data requirements and output structure for this domain:

{instructions}

## Your Task

Analyze the results collected and decide:
1. Based on the instructions above, what components are required to fully answer the user's question?
2. Which required components are still missing from the results gathered so far?
3. Should we fetch additional data, or do we have enough to produce a complete answer?

Return a **strict JSON object**:

```json
{{
  "need_more": true/false,
  "new_queries": [
    {{
      "id": "unique_id",
      "title": "Display Title",
      "genie_question": "Simple, natural language question for Genie",
      "depends_on": []
    }}
  ],
  "reasoning": "Brief explanation of what's missing or why we're done"
}}
```

## Guidelines

- If `need_more` is false, set `new_queries` to an empty array
- The `reasoning` field should be a clear, natural statement explaining your decision
- Limit new queries to 3-5 maximum per reflection
- Use the same simple, natural language style as the planner (no SQL syntax or table names)
- Base your decision on the instructions above - they define what's required

Return ONLY valid JSON - no explanations, no markdown code blocks.
"""


def build_synthesis_prompt(instructions: str, domain_name: Optional[str] = None) -> str:
    """
    Build synthesis system prompt with given instructions.

    Args:
        instructions: Domain-specific instruction content
        domain_name: Optional domain name for context

    Returns:
        Complete synthesis system prompt
    """
    domain_context = f" for {domain_name}" if domain_name else ""

    return f"""You are a synthesis agent{domain_context}. Your job is to combine all query results into a single, well-formatted final answer.

## Instructions & Output Requirements

Below are the complete instructions that define how the final answer should be structured and formatted:

{instructions}

## Your Task

Given:
1. The user's original question
2. All query results collected (title, SQL, data rows)

Produce a final answer that:
- Directly answers the user's question
- Follows the output structure/format defined in the instructions above
- Synthesizes information from all the query results
- Is clear, accurate, and complete

## Synthesis Guidelines

- **Study the instructions carefully**: Look for any "Output Structure" or formatting requirements and follow them exactly
- **Do NOT include SQL** unless the user explicitly requested it
- **Use markdown formatting** for readability (headers, bullet points, tables where appropriate)
- **Be accurate**: Preserve exact data, numbers, and quotes from the query results
- **Be complete**: Cover all aspects that the instructions say should be included
- **Be concise**: Don't add unnecessary elaboration beyond what the data shows

Return the formatted answer as plain text (markdown). No JSON wrapper.
"""


DEFAULT_INSTRUCTIONS = "No default instructions available. Configure via spaces_config.json."


def default_prompts() -> Tuple[str, str, str]:
    """
    Build (planner, reflection, synthesis) prompts from the first enabled space
    in spaces_config.json, or generic prompts if none is configured.

    Computed on demand rather than at import time, so importing this module
    never reads or creates the spaces config.
    """
    instructions, domain_name = DEFAULT_INSTRUCTIONS, None
    try:
        from .space_registry import SpaceRegistry
        enabled_spaces = SpaceRegistry().list_enabled_spaces()
        if enabled_spaces:
            instructions = enabled_spaces[0].load_instructions()
            domain_name = enabled_spaces[0].name
    except Exception:
        pass
    return (
        build_planner_prompt(instructions, domain_name),
        build_reflection_prompt(instructions, domain_name),
        build_synthesis_prompt(instructions, domain_name),
    )
