"""
Reasoning agent orchestrator.
Implements the plan → execute → reflect → synthesize loop with streaming thinking trace.
"""

import logging
from typing import List, Generator, Optional, Dict, Any, Callable
from datetime import datetime

from query_logger import get_query_logger

from .schemas import PlannedQuery, GenieResult, ThinkingStep, FinalAnswer
from .genie_client import GenieClient
from .llm_planner import LLMPlanner
from .router import RouterClassifier
from .space_registry import SpaceRegistry, GenieSpaceConfig

logger = logging.getLogger(__name__)
query_logger = get_query_logger()


class ReasoningAgent:
    """Orchestrates LLM planning, Genie execution, reflection, and synthesis."""

    def __init__(
        self,
        workspace_url: str,
        api_token: str,
        space_id: Optional[str] = None,
        model_name: Optional[str] = None,
        use_router: bool = False,
        registry: Optional[SpaceRegistry] = None,
        reflection_interval: int = 4,
        max_total_queries: int = 15,
    ):
        """
        Initialize reasoning agent with optional routing support.

        Args:
            workspace_url: Databricks workspace URL
            api_token: Databricks API token
            space_id: Default Genie space ID (optional if using router)
            model_name: MLflow model endpoint name (required)
            use_router: Enable automatic routing to select space per query
            registry: Space registry (creates default if None)
            reflection_interval: Reflect after every N queries
            max_total_queries: Maximum total Genie queries to prevent runaway
        """
        self.workspace_url = workspace_url
        self.api_token = api_token
        self.default_space_id = space_id
        self.model_name = model_name
        self.use_router = use_router
        self.registry = registry or SpaceRegistry()
        self.reflection_interval = reflection_interval
        self.max_total_queries = max_total_queries

        # Initialize router if enabled
        if self.use_router and self.model_name:
            self.router = RouterClassifier(
                workspace_url=workspace_url,
                api_token=api_token,
                model_name=model_name,
                registry=self.registry
            )
        else:
            self.router = None

        # Note: Genie client and planner created per-query after routing
        self.current_genie_client = None
        self.current_planner = None

        logger.info(
            f"ReasoningAgent initialized - routing: {use_router}, "
            f"reflection_interval: {reflection_interval}, max_queries: {max_total_queries}"
        )

    def execute(
        self, user_question: str, preferred_space_id: Optional[str] = None
    ) -> Generator[ThinkingStep | FinalAnswer, None, None]:
        """
        Execute reasoning loop with streaming thinking trace and optional routing.

        Yields ThinkingStep events during execution and FinalAnswer at the end.

        Args:
            user_question: User's natural language question
            preferred_space_id: Force specific space ID (skips routing)

        Yields:
            ThinkingStep: Intermediate thinking steps
            FinalAnswer: Final synthesized answer
        """
        # Step 0: Route to appropriate space
        selected_space = self._select_space(user_question, preferred_space_id)

        if not selected_space:
            yield ThinkingStep(type="error", message="No Genie space available")
            yield FinalAnswer(
                content="❌ No Genie space configured",
                queries_executed=0,
                total_rows=0
            )
            return

        # Emit routing decision
        yield ThinkingStep(
            type="reflection",
            message=f"Using space: {selected_space.name} ({selected_space.space_id[:8]}...)"
        )

        # Initialize clients for selected space
        self._initialize_for_space(selected_space)

        # Step 1: Generate initial plan
        logger.info(f"Planning for question: {user_question}")
        try:
            plan = self.current_planner.plan(user_question)
        except Exception as e:
            logger.error(f"Planning failed: {e}")
            yield ThinkingStep(type="error", message=f"Planning failed: {e}")
            yield FinalAnswer(
                content=f"❌ Planning failed: {e}",
                queries_executed=0,
                total_rows=0
            )
            return

        query_queue: List[PlannedQuery] = plan.copy()
        all_results: List[GenieResult] = []
        queries_executed = 0
        seen_query_ids = {q.id for q in query_queue}

        # Step 2: Execute query loop
        while query_queue and queries_executed < self.max_total_queries:
            # Execute next query
            query = query_queue.pop(0)
            queries_executed += 1

            # Emit thinking step
            yield ThinkingStep(type="query", title=query.title, query_id=query.id)

            # Execute Genie query
            logger.info(f"Executing query {queries_executed}/{self.max_total_queries}: {query.title}")
            result = self._execute_genie_query(query)
            all_results.append(result)

            # Emit SQL as a thinking step if available
            if result.sql:
                yield ThinkingStep(
                    type="sql",
                    title=f"SQL: {query.title}",
                    query_id=query.id,
                    sql=result.sql,
                    row_count=len(result.rows)
                )

            if result.error:
                logger.warning(f"Query failed: {result.error}")

            # Step 3: Reflection checkpoint, every reflection_interval queries and
            # whenever the plan runs out, so the planner can add follow-up queries.
            at_checkpoint = queries_executed % self.reflection_interval == 0
            plan_exhausted = not query_queue
            if (at_checkpoint or plan_exhausted) and queries_executed < self.max_total_queries:
                logger.info(f"Reflection checkpoint after {queries_executed} queries")
                try:
                    reflection = self.current_planner.reflect(user_question, all_results)

                    if reflection.need_more and reflection.new_queries:
                        # Emit reflection reasoning
                        yield ThinkingStep(
                            type="reflection",
                            message=reflection.reasoning
                        )

                        # Add new queries to queue
                        for new_query in reflection.new_queries:
                            if new_query.id in seen_query_ids:
                                logger.info(f"Skipping repeated query: {new_query.id}")
                                continue
                            if queries_executed + len(query_queue) < self.max_total_queries:
                                query_queue.append(new_query)
                                seen_query_ids.add(new_query.id)
                                logger.info(f"Added new query: {new_query.title}")

                except Exception as e:
                    logger.warning(f"Reflection failed: {e}")
                    # Continue without reflection

        # Check if we hit max queries limit
        if queries_executed >= self.max_total_queries and query_queue:
            logger.warning(f"Hit max queries limit ({self.max_total_queries})")
            yield ThinkingStep(
                type="reflection",
                message=f"Reached maximum query limit ({self.max_total_queries}). Synthesizing with current results."
            )

        # Step 4: Synthesize final answer
        logger.info(f"Synthesizing final answer from {len(all_results)} results")
        try:
            final_content = self.current_planner.synthesize(user_question, all_results)
            total_rows = sum(len(r.rows) for r in all_results)

            yield FinalAnswer(
                content=final_content,
                queries_executed=queries_executed,
                total_rows=total_rows
            )

        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            yield FinalAnswer(
                content=f"❌ Synthesis failed: {e}\n\nPartial results collected from {queries_executed} queries.",
                queries_executed=queries_executed,
                total_rows=sum(len(r.rows) for r in all_results)
            )

    def _select_space(
        self, user_question: str, preferred_space_id: Optional[str]
    ) -> Optional[GenieSpaceConfig]:
        """
        Select appropriate Genie space via routing or preference.

        Args:
            user_question: User's question
            preferred_space_id: Preferred space ID (skips routing)

        Returns:
            Selected GenieSpaceConfig or None
        """
        # If preferred space specified, use it
        if preferred_space_id:
            space = self.registry.get_space(preferred_space_id)
            if space and space.enabled:
                logger.info(f"Using preferred space: {space.name}")
                return space
            logger.warning(f"Preferred space {preferred_space_id} not available")

        # Use router if enabled
        if self.use_router and self.router:
            try:
                space = self.router.route(user_question, use_llm=True)
                logger.info(f"Router selected: {space.name}")
                return space
            except Exception as e:
                logger.warning(f"Routing failed: {e}, using fallback")

        # Fallback to default space ID (e.g. GENIE_SPACE_ID). It does not have to be
        # registered in spaces_config.json; use it without space-specific instructions.
        if self.default_space_id:
            space = self.registry.get_space(self.default_space_id)
            if space:
                logger.info(f"Using default space: {space.name}")
                return space
            logger.info("Default space not in registry; using it without instructions")
            return GenieSpaceConfig(
                space_id=self.default_space_id,
                name="Default space",
                description="Space from GENIE_SPACE_ID",
                instruction_file="",
                keywords=[],
            )

        # Ultimate fallback: first enabled space
        enabled_spaces = self.registry.list_enabled_spaces()
        if enabled_spaces:
            logger.info(f"Using fallback space: {enabled_spaces[0].name}")
            return enabled_spaces[0]

        logger.error("No Genie space available")
        return None

    def _initialize_for_space(self, space: GenieSpaceConfig) -> None:
        """
        Initialize Genie client and planner for selected space.

        Args:
            space: Selected Genie space configuration
        """
        # Create Genie client for this space
        self.current_genie_client = GenieClient(
            workspace_url=self.workspace_url,
            api_token=self.api_token,
            space_id=space.space_id
        )

        # Load instructions for this space
        instructions = space.load_instructions()

        # Create LLM planner with space-specific instructions
        self.current_planner = LLMPlanner(
            workspace_url=self.workspace_url,
            api_token=self.api_token,
            model_name=self.model_name,
            instructions=instructions,
            domain_name=space.name
        )

        logger.info(f"Initialized clients for space: {space.name}")

    def _execute_genie_query(self, query: PlannedQuery) -> GenieResult:
        """Execute a single Genie query and return structured result."""
        response = self.current_genie_client.execute_query(query.genie_question)

        # Extract SQL and rows from attachments
        sql = None
        rows = []
        schema = None
        statement_id = None

        for attachment in response.get("attachments", []):
            if isinstance(attachment, dict) and "query" in attachment:
                query_data = attachment["query"]
                sql = query_data.get("query")
                statement_id = query_data.get("statement_id")

                # Extract rows from query_result
                query_result = query_data.get("query_result", {})
                if isinstance(query_result, dict):
                    rows = query_result.get("data_array", [])
                    schema = query_result.get("schema")

        # If no rows in attachment but we have statement_id, fetch from statement API
        if statement_id and not rows:
            logger.info(f"No rows in attachment, fetching from statement API: {statement_id}")
            try:
                import requests
                statement_url = f"{self.workspace_url}/api/2.0/sql/statements/{statement_id}"
                headers = {
                    "Authorization": f"Bearer {self.api_token}",
                    "Content-Type": "application/json"
                }
                stmt_resp = requests.get(statement_url, headers=headers, timeout=30)
                stmt_resp.raise_for_status()
                stmt_data = stmt_resp.json()

                result = stmt_data.get("result", {})
                data_array = result.get("data_array", [])

                # Get schema from manifest - extract columns list only
                if not schema:
                    manifest = stmt_data.get("manifest", {})
                    schema_obj = manifest.get("schema", {})
                    # Schema should be a list of column dicts, not the full schema object
                    if isinstance(schema_obj, dict):
                        schema = schema_obj.get("columns", [])
                    elif isinstance(schema_obj, list):
                        schema = schema_obj
                    else:
                        schema = None

                # Convert List[List] to List[Dict] using schema column names
                if data_array and schema:
                    # schema is already the columns list now
                    column_names = [col.get("name", f"col_{i}") for i, col in enumerate(schema)]

                    # Convert each row (list) to dict
                    rows = []
                    for row_list in data_array:
                        if isinstance(row_list, list):
                            row_dict = {column_names[i]: row_list[i] if i < len(row_list) else None
                                       for i in range(len(column_names))}
                            rows.append(row_dict)
                        elif isinstance(row_list, dict):
                            # Already a dict, use as-is
                            rows.append(row_list)
                else:
                    rows = data_array if isinstance(data_array, list) else []

                logger.info(f"Fetched {len(rows)} rows from statement API")
            except Exception as e:
                logger.warning(f"Failed to fetch statement result: {e}")

        # Log SQL query if available
        if sql:
            logger.info(f"SQL generated for '{query.title}':\n{sql}")
            logger.info(f"Result: {len(rows)} rows returned")

            # Log to query_logger for file persistence
            query_logger.log_sql_query(
                query=sql,
                statement_id=statement_id,
                conversation_id=response.get("conversation_id"),
                metadata={
                    "query_id": query.id,
                    "query_title": query.title,
                    "genie_question": query.genie_question,
                    "row_count": len(rows),
                    "status": response.get("status")
                }
            )

        # Convert error to string if present (API may return dict or string)
        error_value = response.get("error")
        error_str = None
        if error_value:
            if isinstance(error_value, dict):
                # Format dict errors as readable string
                error_str = str(error_value)
            else:
                error_str = str(error_value)

        return GenieResult(
            query_id=query.id,
            title=query.title,
            conversation_id=response.get("conversation_id", "unknown"),
            message_id=response.get("message_id", "unknown"),
            status=response.get("status", "UNKNOWN"),
            sql=sql,
            rows=rows,
            schema=schema,
            error=error_str
        )
