"""
Query and Execution Logger for Genie LangGraph Application
Logs all queries, LLM calls, routing decisions, and Genie calls to local files.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import threading

# Thread-safe singleton for query logging
_logger_instance = None
_logger_lock = threading.Lock()


class QueryLogger:
    """
    Centralized logger for all Genie execution traces.
    Logs to individual files in the logs/ directory.
    """

    def __init__(self, logs_dir: str = "logs"):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(exist_ok=True)

        # Create subdirectories
        (self.logs_dir / "queries").mkdir(exist_ok=True)
        (self.logs_dir / "llm_calls").mkdir(exist_ok=True)
        (self.logs_dir / "routing").mkdir(exist_ok=True)
        (self.logs_dir / "genie_calls").mkdir(exist_ok=True)
        (self.logs_dir / "reasoning").mkdir(exist_ok=True)

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Set up file handlers
        self._setup_loggers()

    def _setup_loggers(self):
        """Set up separate loggers for each type."""
        # Main execution log
        self.main_logger = logging.getLogger("genie.main")
        self.main_logger.setLevel(logging.DEBUG)
        main_handler = logging.FileHandler(
            self.logs_dir / f"execution_{self.session_id}.log"
        )
        main_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        self.main_logger.addHandler(main_handler)

        # Query logger
        self.query_logger = logging.getLogger("genie.queries")
        self.query_logger.setLevel(logging.DEBUG)
        query_handler = logging.FileHandler(
            self.logs_dir / "queries" / f"queries_{self.session_id}.log"
        )
        query_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(message)s')
        )
        self.query_logger.addHandler(query_handler)

        # LLM logger
        self.llm_logger = logging.getLogger("genie.llm")
        self.llm_logger.setLevel(logging.DEBUG)
        llm_handler = logging.FileHandler(
            self.logs_dir / "llm_calls" / f"llm_{self.session_id}.log"
        )
        llm_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(message)s')
        )
        self.llm_logger.addHandler(llm_handler)

    def log_sql_query(self, query: str, statement_id: Optional[str] = None,
                     conversation_id: Optional[str] = None, metadata: Optional[Dict] = None):
        """Log SQL query execution."""
        timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "type": "sql_query",
            "query": query,
            "statement_id": statement_id,
            "conversation_id": conversation_id,
            "metadata": metadata or {}
        }

        # Log to file
        self.query_logger.info(json.dumps(log_entry, indent=2))

        # Also log to main
        self.main_logger.info(f"SQL Query executed - Statement ID: {statement_id}")

        # Flush logs immediately
        for handler in self.query_logger.handlers:
            handler.flush()
        for handler in self.main_logger.handlers:
            handler.flush()

        # Save individual query file
        if statement_id:
            query_file = self.logs_dir / "queries" / f"query_{statement_id}.sql"
            with open(query_file, 'w') as f:
                f.write(f"-- Timestamp: {timestamp}\n")
                f.write(f"-- Statement ID: {statement_id}\n")
                f.write(f"-- Conversation ID: {conversation_id}\n")
                f.write(f"-- Metadata: {json.dumps(metadata)}\n\n")
                f.write(query)

        return log_entry

    def log_genie_call(self, user_message: str, conversation_id: Optional[str] = None,
                      response: Optional[Dict] = None, duration: Optional[float] = None):
        """Log Genie API call."""
        timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "type": "genie_call",
            "user_message": user_message,
            "conversation_id": conversation_id,
            "response_status": response.get("status") if response else None,
            "duration_seconds": duration,
            "message_id": response.get("message_id") if response else None
        }

        self.main_logger.info(
            f"Genie Call - Conv: {conversation_id[:8] if conversation_id else 'N/A'}, "
            f"Status: {log_entry['response_status']}, Duration: {duration:.2f}s"
        )

        # Save full response
        if response:
            genie_file = self.logs_dir / "genie_calls" / f"genie_{timestamp.replace(':', '-')}.json"
            with open(genie_file, 'w') as f:
                json.dump({
                    "timestamp": timestamp,
                    "user_message": user_message,
                    "conversation_id": conversation_id,
                    "response": response,
                    "duration_seconds": duration
                }, f, indent=2, default=str)

        return log_entry

    def log_llm_call(self, model: str, prompt: str, response: str,
                    purpose: str = "enrichment", metadata: Optional[Dict] = None):
        """Log LLM API call."""
        timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "type": "llm_call",
            "model": model,
            "purpose": purpose,
            "prompt_length": len(prompt),
            "response_length": len(response),
            "metadata": metadata or {}
        }

        self.llm_logger.info(json.dumps(log_entry, indent=2))
        self.main_logger.info(f"LLM Call - Model: {model}, Purpose: {purpose}")

        # Save full LLM interaction
        llm_file = self.logs_dir / "llm_calls" / f"llm_{timestamp.replace(':', '-')}.json"
        with open(llm_file, 'w') as f:
            json.dump({
                "timestamp": timestamp,
                "model": model,
                "purpose": purpose,
                "prompt": prompt,
                "response": response,
                "metadata": metadata
            }, f, indent=2, default=str)

        return log_entry

    def log_routing_decision(self, question: str, selected_space: str,
                            reasoning: str, all_spaces: Optional[List[Dict]] = None):
        """Log routing decision."""
        timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "type": "routing_decision",
            "question": question,
            "selected_space": selected_space,
            "reasoning": reasoning,
            "all_spaces": all_spaces or []
        }

        self.main_logger.info(f"Routing Decision - Selected: {selected_space}")

        # Save routing decision
        routing_file = self.logs_dir / "routing" / f"routing_{timestamp.replace(':', '-')}.json"
        with open(routing_file, 'w') as f:
            json.dump(log_entry, f, indent=2, default=str)

        return log_entry

    def log_reasoning_step(self, step_name: str, status: str,
                          details: Optional[Dict] = None, error: Optional[str] = None):
        """Log LangGraph reasoning step."""
        timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "type": "reasoning_step",
            "step_name": step_name,
            "status": status,
            "details": details or {},
            "error": error
        }

        self.main_logger.info(f"Reasoning Step - {step_name}: {status}")

        # Append to reasoning log
        reasoning_file = self.logs_dir / "reasoning" / f"reasoning_{self.session_id}.jsonl"
        with open(reasoning_file, 'a') as f:
            f.write(json.dumps(log_entry, default=str) + "\n")

        return log_entry

    def log_query_result(self, statement_id: str, row_count: int,
                        columns: Optional[List[str]] = None,
                        execution_time: Optional[float] = None):
        """Log query result metadata."""
        timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "type": "query_result",
            "statement_id": statement_id,
            "row_count": row_count,
            "columns": columns or [],
            "execution_time_seconds": execution_time
        }

        self.query_logger.info(json.dumps(log_entry, indent=2))
        self.main_logger.info(
            f"Query Result - Statement: {statement_id}, Rows: {row_count}, "
            f"Time: {execution_time:.2f}s"
        )

        return log_entry

    def create_session_summary(self, queries_executed: int, llm_calls: int,
                              total_rows: int, duration: float):
        """Create summary file for the session."""
        summary = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "total_queries": queries_executed,
            "total_llm_calls": llm_calls,
            "total_rows_processed": total_rows,
            "session_duration_seconds": duration
        }

        summary_file = self.logs_dir / f"session_summary_{self.session_id}.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        return summary


def get_query_logger() -> QueryLogger:
    """Get or create the singleton query logger instance."""
    global _logger_instance

    if _logger_instance is None:
        with _logger_lock:
            if _logger_instance is None:
                _logger_instance = QueryLogger()

    return _logger_instance
