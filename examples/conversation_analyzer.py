"""
Genie Conversation Analyzer & Report Generator
Export chat conversations and create analysis reports
"""

import json
import csv
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ConversationAnalyzer:
    """Analyze and export Genie conversations."""

    def __init__(self, conversation_data: Dict[str, Any]):
        """
        Initialize analyzer with conversation data.

        Args:
            conversation_data: Full conversation data from API
        """
        self.data = conversation_data
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path("conversation_exports")
        self.output_dir.mkdir(exist_ok=True)

    def export_json(self) -> Path:
        """Export conversation as JSON."""
        filename = self.output_dir / f"conversation_{self.timestamp}.json"
        with open(filename, 'w') as f:
            json.dump(self.data, f, indent=2, default=str)
        logger.info(f"Exported JSON: {filename}")
        return filename

    def export_csv(self) -> Path:
        """Export conversation messages as CSV."""
        filename = self.output_dir / f"messages_{self.timestamp}.csv"

        messages = []
        if isinstance(self.data, dict):
            if "messages" in self.data:
                messages = self.data["messages"]

        if messages:
            df = pd.DataFrame(messages)
            df.to_csv(filename, index=False)
            logger.info(f"Exported CSV: {filename}")

        return filename

    def extract_queries(self) -> List[Dict[str, Any]]:
        """Extract all SQL queries from attachments."""
        queries = []

        def extract_from_attachments(attachments):
            for att in attachments:
                if "query" in att:
                    queries.append({
                        "query": att["query"].get("query", ""),
                        "description": att["query"].get("description", ""),
                        "row_count": att["query"].get("query_result_metadata", {}).get("row_count", 0)
                    })

        # Handle different data structures
        if isinstance(self.data, dict):
            if "attachments" in self.data:
                extract_from_attachments(self.data["attachments"])
            elif "messages" in self.data:
                for msg in self.data["messages"]:
                    if isinstance(msg, dict) and "attachments" in msg:
                        extract_from_attachments(msg["attachments"])

        return queries

    def export_queries(self) -> Path:
        """Export all SQL queries to a file."""
        queries = self.extract_queries()
        filename = self.output_dir / f"queries_{self.timestamp}.sql"

        with open(filename, 'w') as f:
            for i, q in enumerate(queries, 1):
                f.write(f"-- Query {i}: {q.get('description', 'N/A')}\n")
                f.write(f"-- Result rows: {q.get('row_count', 'N/A')}\n\n")
                f.write(f"{q.get('query', '')}\n\n")
                f.write("-" * 80 + "\n\n")

        logger.info(f"Exported queries: {filename}")
        return filename

    def extract_insights(self) -> List[str]:
        """Extract text insights from conversation."""
        insights = []

        def extract_from_attachments(attachments):
            for att in attachments:
                if "text" in att and "content" in att["text"]:
                    insights.append(att["text"]["content"])

        if isinstance(self.data, dict):
            if "attachments" in self.data:
                extract_from_attachments(self.data["attachments"])
            elif "messages" in self.data:
                for msg in self.data["messages"]:
                    if isinstance(msg, dict) and "attachments" in msg:
                        extract_from_attachments(msg["attachments"])

        return insights

    def export_report(self) -> Path:
        """Export a comprehensive report."""
        filename = self.output_dir / f"report_{self.timestamp}.md"

        with open(filename, 'w') as f:
            # Header
            f.write("# Genie Conversation Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # Metadata
            f.write("## Conversation Details\n")
            if isinstance(self.data, dict):
                f.write(f"- **Conversation ID:** {self.data.get('conversation_id', 'N/A')}\n")
                f.write(f"- **Status:** {self.data.get('status', 'N/A')}\n")
            f.write("\n")

            # Queries
            f.write("## Generated Queries\n\n")
            queries = self.extract_queries()
            for i, q in enumerate(queries, 1):
                f.write(f"### Query {i}\n")
                f.write(f"**Description:** {q.get('description', 'N/A')}\n\n")
                f.write(f"**Row Count:** {q.get('row_count', 'N/A')}\n\n")
                f.write("```sql\n")
                f.write(f"{q.get('query', '')}\n")
                f.write("```\n\n")

            # Insights
            f.write("## Analysis Insights\n\n")
            insights = self.extract_insights()
            for i, insight in enumerate(insights, 1):
                f.write(f"### Insight {i}\n")
                f.write(f"{insight}\n\n")

        logger.info(f"Exported report: {filename}")
        return filename

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of conversation."""
        queries = self.extract_queries()
        insights = self.extract_insights()

        return {
            "query_count": len(queries),
            "insight_count": len(insights),
            "total_rows": sum(q.get("row_count", 0) for q in queries),
            "timestamp": self.timestamp
        }


class ConversationLogger:
    """Log conversation execution times and stages."""

    def __init__(self, log_file: Optional[str] = None):
        """Initialize logger."""
        self.log_file = log_file or f"logs/conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self.stages = {}
        self.start_time = None

        # Create logs directory
        Path("logs").mkdir(exist_ok=True)

        # Setup logging
        logging.basicConfig(
            filename=self.log_file,
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

    def start_stage(self, stage_name: str):
        """Start timing a stage."""
        self.stages[stage_name] = {
            "start": datetime.now(),
            "end": None,
            "duration": None
        }
        logger.info(f"Starting stage: {stage_name}")

    def end_stage(self, stage_name: str):
        """End timing a stage."""
        if stage_name in self.stages:
            self.stages[stage_name]["end"] = datetime.now()
            duration = (self.stages[stage_name]["end"] - self.stages[stage_name]["start"]).total_seconds()
            self.stages[stage_name]["duration"] = duration
            logger.info(f"Completed stage: {stage_name} ({duration:.2f}s)")

    def get_summary(self) -> Dict[str, Any]:
        """Get execution summary."""
        return {
            "log_file": self.log_file,
            "stages": self.stages,
            "total_duration": sum(s.get("duration", 0) for s in self.stages.values() if s.get("duration"))
        }

    def export_summary(self) -> Path:
        """Export summary as JSON."""
        summary_file = Path(self.log_file).parent / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w') as f:
            json.dump(self.get_summary(), f, indent=2, default=str)
        return summary_file


def generate_conversation_metrics(conversation_data: Dict[str, Any]) -> Dict[str, Any]:
    """Generate metrics from conversation data."""
    analyzer = ConversationAnalyzer(conversation_data)

    metrics = {
        "conversation_id": conversation_data.get("conversation_id", "N/A"),
        "total_queries": len(analyzer.extract_queries()),
        "total_insights": len(analyzer.extract_insights()),
        "query_statistics": {
            "total_rows_processed": sum(q.get("row_count", 0) for q in analyzer.extract_queries()),
            "average_row_count": (
                sum(q.get("row_count", 0) for q in analyzer.extract_queries()) /
                max(len(analyzer.extract_queries()), 1)
            )
        },
        "export_timestamp": analyzer.timestamp
    }

    return metrics

