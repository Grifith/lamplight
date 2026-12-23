"""
Memory Management System with ChromaDB
Implements both short-term (session) and long-term (persistent) memory for conversations
"""

import json
import uuid
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Try to import ChromaDB, but continue if not available (Python 3.14 compatibility)
try:
    import chromadb
    CHROMADB_AVAILABLE = True
except (ImportError, Exception) as e:
    CHROMADB_AVAILABLE = False
    logger.warning(f"ChromaDB not available: {e}. Using in-memory fallback.")


class MemorySystem:
    """
    Manages short-term and long-term memory using ChromaDB.

    Short-term: Current conversation context (session-based)
    Long-term: Persistent conversation history and embeddings
    """

    def __init__(self, persist_dir: str = "./memory_db"):
        """Initialize memory system with ChromaDB (or fallback if unavailable)."""
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(exist_ok=True)

        # In-memory storage (always available)
        self.short_term_cache: Dict[str, Any] = {}
        self.long_term_cache: Dict[str, List[Dict]] = {
            "insights": [],
            "patterns": [],
            "queries": []
        }
        self.conversation_id: Optional[str] = None

        # ChromaDB collections (if available)
        self.chromadb_available = CHROMADB_AVAILABLE
        self.client = None
        self.short_term_collection = None
        self.long_term_collection = None
        self.context_collection = None

        if CHROMADB_AVAILABLE:
            try:
                # Initialize ChromaDB client
                self.client = chromadb.PersistentClient(path=str(self.persist_dir))

                # Create collections
                self.short_term_collection = self.client.get_or_create_collection(
                    name="short_term_memory",
                    metadata={"hnsw:space": "cosine"}
                )

                self.long_term_collection = self.client.get_or_create_collection(
                    name="long_term_memory",
                    metadata={"hnsw:space": "cosine"}
                )

                self.context_collection = self.client.get_or_create_collection(
                    name="context_memory",
                    metadata={"hnsw:space": "cosine"}
                )

                logger.info(f"ChromaDB initialized with persist_dir: {persist_dir}")
            except Exception as e:
                logger.warning(f"ChromaDB initialization failed: {e}. Using in-memory fallback.")
                self.chromadb_available = False
        else:
            logger.info("Using in-memory memory system (ChromaDB not available)")


    def start_conversation(self, conversation_id: Optional[str] = None) -> str:
        """Start a new conversation with optional ID."""
        if conversation_id is None:
            conversation_id = str(uuid.uuid4())

        existing_id = self.short_term_cache.get("conversation_id")
        # Do not reset short-term cache when re-selecting the same active conversation.
        if self.conversation_id == conversation_id and existing_id == conversation_id:
            return conversation_id

        self.conversation_id = conversation_id
        self.short_term_cache = {
            "conversation_id": conversation_id,
            "messages": [],
            "context": {},
            "started_at": datetime.now().isoformat()
        }

        logger.info(f"Started conversation: {conversation_id}")
        return conversation_id

    def rebind_conversation(self, old_conversation_id: Optional[str], new_conversation_id: Optional[str]) -> None:
        """Rebind short-term memory records from an old conversation ID to a new one."""
        if not new_conversation_id:
            return
        if old_conversation_id == new_conversation_id:
            self.conversation_id = new_conversation_id
            self.short_term_cache["conversation_id"] = new_conversation_id
            return

        self.conversation_id = new_conversation_id
        self.short_term_cache["conversation_id"] = new_conversation_id

        if self.chromadb_available and self.short_term_collection and old_conversation_id:
            try:
                results = self.short_term_collection.get(where={"conversation_id": old_conversation_id})
                ids = results.get("ids", []) if results else []
                metadatas = results.get("metadatas", []) if results else []
                if ids and metadatas:
                    updated = []
                    for metadata in metadatas:
                        payload = dict(metadata or {})
                        payload["conversation_id"] = new_conversation_id
                        updated.append(payload)
                    self.short_term_collection.update(ids=ids, metadatas=updated)
            except Exception as e:
                logger.warning(f"Failed to rebind conversation metadata in ChromaDB: {e}")

    def add_short_term_memory(
        self,
        content: str,
        metadata: Dict[str, Any],
        memory_type: str = "message"
    ) -> str:
        """
        Add content to short-term memory.

        Args:
            content: The content to store
            metadata: Additional metadata
            memory_type: Type of memory (message, thought, decision, etc.)

        Returns:
            Memory ID
        """
        memory_id = str(uuid.uuid4())

        # Store in in-memory cache
        if "messages" not in self.short_term_cache:
            self.short_term_cache["messages"] = []

        memory_item = {
            "id": memory_id,
            "content": content,
            "type": memory_type,
            "metadata": metadata,
            "timestamp": datetime.now().isoformat()
        }

        self.short_term_cache["messages"].append(memory_item)

        # Also store in ChromaDB if available
        if self.chromadb_available and self.short_term_collection:
            try:
                self.short_term_collection.add(
                    ids=[memory_id],
                    documents=[content],
                    metadatas=[{
                        "conversation_id": self.conversation_id,
                        "type": memory_type,
                        "timestamp": datetime.now().isoformat(),
                        **metadata
                    }]
                )
            except Exception as e:
                logger.warning(f"Failed to add to ChromaDB: {e}")

        logger.debug(f"Added short-term memory: {memory_id} (type: {memory_type})")
        return memory_id

    def add_long_term_memory(
        self,
        content: str,
        metadata: Dict[str, Any],
        memory_type: str = "insight"
    ) -> str:
        """
        Add content to long-term memory (persistent).

        Args:
            content: The content to store
            metadata: Additional metadata
            memory_type: Type of memory (insight, pattern, conclusion, etc.)

        Returns:
            Memory ID
        """
        memory_id = str(uuid.uuid4())

        # Store in in-memory long-term cache
        if memory_type not in self.long_term_cache:
            self.long_term_cache[memory_type] = []

        memory_item = {
            "id": memory_id,
            "content": content,
            "type": memory_type,
            "metadata": metadata,
            "timestamp": datetime.now().isoformat(),
            "created_at": datetime.now().isoformat()
        }

        self.long_term_cache[memory_type].append(memory_item)

        # Store in ChromaDB if available
        if self.chromadb_available and self.long_term_collection:
            try:
                self.long_term_collection.add(
                    ids=[memory_id],
                    documents=[content],
                    metadatas=[{
                        "conversation_id": self.conversation_id,
                        "type": memory_type,
                        "timestamp": datetime.now().isoformat(),
                        "created_at": datetime.now().isoformat(),
                        **metadata
                    }]
                )
            except Exception as e:
                logger.warning(f"Failed to add to ChromaDB: {e}")

        logger.info(f"Added long-term memory: {memory_id} (type: {memory_type})")
        return memory_id

    def add_context(self, context_key: str, context_value: Any) -> None:
        """Add contextual information to short-term memory."""
        self.short_term_cache["context"][context_key] = context_value

        # Also store in context collection for semantic search
        if self.chromadb_available and self.context_collection:
            try:
                self.context_collection.add(
                    ids=[f"context_{context_key}_{uuid.uuid4()}"],
                    documents=[json.dumps(context_value) if not isinstance(context_value, str) else context_value],
                    metadatas=[{
                        "conversation_id": self.conversation_id,
                        "context_key": context_key,
                        "timestamp": datetime.now().isoformat()
                    }]
                )
            except Exception as e:
                logger.warning(f"Failed to add context to ChromaDB: {e}")

    def retrieve_short_term_memory(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant short-term memories using semantic search (or fallback).

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of relevant memory items
        """
        memories = []

        if self.chromadb_available and self.short_term_collection:
            try:
                results = self.short_term_collection.query(
                    query_texts=[query],
                    n_results=top_k,
                    where={"conversation_id": self.conversation_id}
                )

                if results and results["documents"]:
                    for i, doc in enumerate(results["documents"][0]):
                        memories.append({
                            "content": doc,
                            "metadata": results["metadatas"][0][i],
                            "distance": results["distances"][0][i] if results["distances"] else None
                        })
                return memories
            except Exception as e:
                logger.warning(f"ChromaDB query failed: {e}. Using fallback.")

        # Fallback: Return recent messages from cache
        if "messages" in self.short_term_cache:
            memories = [
                {
                    "content": msg["content"],
                    "metadata": msg["metadata"],
                    "distance": 0.5
                }
                for msg in self.short_term_cache["messages"][-top_k:]
            ]

        return memories

    def retrieve_long_term_memory(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant long-term memories using semantic search (or fallback).

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of relevant memory items
        """
        memories = []

        if self.chromadb_available and self.long_term_collection:
            try:
                results = self.long_term_collection.query(
                    query_texts=[query],
                    n_results=top_k
                )

                if results and results["documents"]:
                    for i, doc in enumerate(results["documents"][0]):
                        memories.append({
                            "content": doc,
                            "metadata": results["metadatas"][0][i],
                            "distance": results["distances"][0][i] if results["distances"] else None
                        })
                return memories
            except Exception as e:
                logger.warning(f"ChromaDB query failed: {e}. Using fallback.")

        # Fallback: Return all long-term memories from cache
        for memory_type, items in self.long_term_cache.items():
            memories.extend([
                {
                    "content": item["content"],
                    "metadata": item["metadata"],
                    "distance": 0.5
                }
                for item in items[-top_k:]
            ])

        return memories[:top_k]

    def retrieve_context(self, context_key: str) -> Optional[Any]:
        """Retrieve specific context value."""
        return self.short_term_cache.get("context", {}).get(context_key)

    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get summary of current conversation."""
        return {
            "conversation_id": self.conversation_id,
            "started_at": self.short_term_cache.get("started_at"),
            "message_count": len(self.short_term_cache.get("messages", [])),
            "context_keys": list(self.short_term_cache.get("context", {}).keys()),
            "total_messages_stored": len(self.short_term_cache.get("messages", []))
        }

    def clear_short_term_memory(self) -> None:
        """Clear current session's short-term memory."""
        self.short_term_cache = {}
        self.conversation_id = None
        logger.info("Short-term memory cleared")

    def get_conversation_history(self, conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all messages from a conversation."""
        conv_id = conversation_id or self.conversation_id

        if not conv_id or not self.chromadb_available or not self.short_term_collection:
            return []

        results = self.short_term_collection.get(
            where={"conversation_id": conv_id}
        )

        history = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"]):
                history.append({
                    "id": results["ids"][i],
                    "content": doc,
                    "metadata": results["metadatas"][i]
                })

        return history

    def export_memory_state(self, filename: Optional[str] = None) -> str:
        """Export current memory state to JSON file."""
        if filename is None:
            filename = f"memory_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        export_data = {
            "timestamp": datetime.now().isoformat(),
            "conversation_id": self.conversation_id,
            "short_term_cache": self.short_term_cache,
            "conversation_history": self.get_conversation_history()
        }

        export_path = self.persist_dir / filename

        with open(export_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)

        logger.info(f"Memory state exported to {export_path}")
        return str(export_path)

    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about memory usage (in-memory + persisted ChromaDB when available)."""
        in_memory_short_term = len(self.short_term_cache.get("messages", []))
        in_memory_long_term = sum(len(items) for items in self.long_term_cache.values())
        in_memory_context = len(self.short_term_cache.get("context", {}))

        persisted_short_term = 0
        persisted_long_term = 0
        persisted_context = 0

        if self.chromadb_available:
            try:
                if self.short_term_collection:
                    persisted_short_term = self.short_term_collection.count()
            except Exception as e:
                logger.warning(f"Failed to count short-term collection: {e}")
            try:
                if self.long_term_collection:
                    persisted_long_term = self.long_term_collection.count()
            except Exception as e:
                logger.warning(f"Failed to count long-term collection: {e}")
            try:
                if self.context_collection:
                    persisted_context = self.context_collection.count()
            except Exception as e:
                logger.warning(f"Failed to count context collection: {e}")

        # UI keys keep backward compatibility and now represent persisted totals when available.
        short_term_items = persisted_short_term if persisted_short_term > 0 else in_memory_short_term
        long_term_items = persisted_long_term if persisted_long_term > 0 else in_memory_long_term
        context_items = persisted_context if persisted_context > 0 else in_memory_context

        return {
            "short_term_items": short_term_items,
            "long_term_items": long_term_items,
            "context_items": context_items,
            "conversation_id": self.conversation_id,
            "persist_directory": str(self.persist_dir),
            "chromadb_available": self.chromadb_available,
            "in_memory_short_term": in_memory_short_term,
            "in_memory_long_term": in_memory_long_term,
            "in_memory_context": in_memory_context,
            "persisted_short_term": persisted_short_term,
            "persisted_long_term": persisted_long_term,
            "persisted_context": persisted_context,
        }

    def get_all_sessions(self, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve previous sessions from ChromaDB.

        Primary source: long_term_collection
        Fallback source: short_term_collection (message records)
        """
        sessions: List[Dict[str, Any]] = []

        if not self.chromadb_available:
            return sessions

        def _group_sessions(metadatas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            grouped: Dict[str, Dict[str, Any]] = {}
            for metadata in metadatas or []:
                if not metadata:
                    continue
                conv_id = metadata.get("conversation_id")
                if not conv_id or conv_id == "unknown":
                    continue
                timestamp = metadata.get("timestamp") or metadata.get("created_at") or ""
                if conv_id not in grouped:
                    grouped[conv_id] = {
                        "conversation_id": conv_id,
                        "message_count": 0,
                        "last_updated": timestamp,
                        "first_message": None,
                    }
                grouped[conv_id]["message_count"] += 1
                if timestamp and timestamp > (grouped[conv_id]["last_updated"] or ""):
                    grouped[conv_id]["last_updated"] = timestamp
            items = list(grouped.values())
            items.sort(key=lambda x: x.get("last_updated", ""), reverse=True)
            return items

        # 1) Try long-term first
        try:
            if self.long_term_collection:
                long_term_results = self.long_term_collection.get()
                sessions = _group_sessions(long_term_results.get("metadatas", []) if long_term_results else [])
                if sessions:
                    return sessions[:limit]
        except Exception as e:
            logger.warning(f"Failed to retrieve sessions from long-term ChromaDB: {e}")

        # 2) Fallback: derive sessions from short-term messages
        try:
            if self.short_term_collection:
                short_term_results = self.short_term_collection.get()
                sessions = _group_sessions(short_term_results.get("metadatas", []) if short_term_results else [])
                return sessions[:limit]
        except Exception as e:
            logger.warning(f"Failed to retrieve sessions from short-term ChromaDB: {e}")

        return []

    def get_session_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve all messages for a specific session.

        Args:
            conversation_id: The conversation ID to retrieve

        Returns:
            List of messages with content and metadata
        """
        if not self.chromadb_available or not self.short_term_collection:
            return []

        try:
            results = self.short_term_collection.get(
                where={"conversation_id": conversation_id}
            )

            messages = []
            if results and results.get("documents"):
                for i, doc in enumerate(results["documents"]):
                    metadata = results.get("metadatas", [{}])[i] if i < len(results.get("metadatas", [])) else {}
                    messages.append({
                        "id": results.get("ids", [])[i] if i < len(results.get("ids", [])) else str(i),
                        "content": doc,
                        "metadata": metadata,
                        "timestamp": metadata.get("timestamp", "")
                    })

            return messages
        except Exception as e:
            logger.warning(f"Failed to retrieve session messages: {e}")
            return []

    def get_session_summary(self, conversation_id: str) -> Dict[str, Any]:
        """
        Get summary of a specific conversation session.

        Args:
            conversation_id: The conversation ID

        Returns:
            Summary dictionary with session details
        """
        messages = self.get_session_messages(conversation_id)

        if not messages:
            return {
                "conversation_id": conversation_id,
                "message_count": 0,
                "first_message": "No messages found",
                "last_updated": ""
            }

        # Extract timestamps
        timestamps = [m.get("timestamp", "") for m in messages if m.get("timestamp")]
        timestamps.sort()

        # Count message types
        user_messages = sum(1 for m in messages if "user" in str(m.get("metadata", {}).get("type", "")).lower())
        assistant_messages = sum(1 for m in messages if "assistant" in str(m.get("metadata", {}).get("type", "")).lower())

        # Get first message content
        first_message = messages[0].get("content", "")[:100] if messages else ""

        return {
            "conversation_id": conversation_id,
            "message_count": len(messages),
            "user_messages": user_messages,
            "assistant_messages": assistant_messages,
            "first_message": first_message,
            "first_timestamp": timestamps[0] if timestamps else "",
            "last_updated": timestamps[-1] if timestamps else ""
        }
