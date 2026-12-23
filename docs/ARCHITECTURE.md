# 🏗️ Architecture & Technical Details

**How the system works under the hood**

---

## 🎯 System Architecture

### High-Level Overview
```
┌─────────────────────────────────────────┐
│     Streamlit UI Layer                  │
│  - Chat interface                       │
│  - Session sidebar                      │
│  - Message display                      │
└────────────────────┬────────────────────┘
                     │ Uses
┌────────────────────▼────────────────────┐
│     Application Layer                   │
│  - streamlit_app_langgraph.py           │
│  - genie_graph.py (LangGraph)           │
│  - Message handling                     │
└────────────────────┬────────────────────┘
                     │ Uses
┌────────────────────▼────────────────────┐
│     Memory System                       │
│  - memory_system.py                     │
│  - Session management                   │
│  - Message storage                      │
└────────────────────┬────────────────────┘
                     │ Stores in
┌────────────────────▼────────────────────┐
│     ChromaDB Vector Database            │
│  - Session data                         │
│  - Message embeddings                   │
│  - Vector search                        │
└─────────────────────────────────────────┘
```

---

## 💾 Data Flow

### Message Saving
```
1. User Input
   ↓
2. Streamlit App receives message
   ↓
3. Add to st.session_state.messages
   ↓
4. MemorySystem.add_short_term_memory()
   ↓
5. Store in ChromaDB (short_term_collection)
   ↓
6. Messages persisted locally
```

### Session Loading
```
1. App starts
   ↓
2. Call memory.get_all_sessions()
   ↓
3. Query ChromaDB for recent sessions
   ↓
4. Display in sidebar
   ↓
5. User clicks session
   ↓
6. Call memory.get_session_messages()
   ↓
7. Load all messages into st.session_state
   ↓
8. Render conversation
```

---

## 📁 Core Components

### memory_system.py
**Purpose:** Manage all session and conversation storage

**Key Methods:**
```python
class MemorySystem:
    def __init__(persist_dir="./memory_db")
        """Initialize memory system"""

    def start_conversation(conversation_id=None)
        """Start or resume a conversation"""

    def add_short_term_memory(content, metadata)
        """Add message to current session"""

    def get_all_sessions(limit=5)
        """Get recent sessions"""

    def get_session_messages(conversation_id)
        """Get all messages from session"""

    def get_session_summary(conversation_id)
        """Get session statistics"""
```

### streamlit_app_langgraph.py
**Purpose:** Main web interface

**Key Sections:**
- **Sidebar:** Configuration, session management, previous sessions
- **Chat Area:** Message display and input
- **Session Display:** LangGraph execution steps

### genie_graph.py
**Purpose:** LangGraph execution engine

**Key Functions:**
- Multi-step reasoning pipeline
- Node execution and state management
- Integration with LLMs

---

## 🗄️ Database Schema

### ChromaDB Collections

#### short_term_collection
```
{
  "id": "unique_message_id",
  "documents": ["message content"],
  "metadatas": [{
    "conversation_id": "session_id",
    "type": "user_query|assistant_response",
    "role": "user|assistant",
    "timestamp": "ISO_timestamp"
  }]
}
```

#### long_term_collection
```
{
  "id": "unique_session_id",
  "documents": ["session summary"],
  "metadatas": [{
    "conversation_id": "session_id",
    "message_count": 12,
    "first_message": "preview",
    "last_updated": "ISO_timestamp"
  }]
}
```

### Storage Location
```
memory_db/
├── chroma.sqlite3                    # Main database
├── chroma_embeddings/
│   ├── embeddings.parquet           # ONNX embeddings
│   └── metadata.json
└── index/                           # Index files
```

---

## 🔗 Integration Points

### OpenAI Integration
```python
from langchain_community.llms import ChatOpenAI

llm = ChatOpenAI(
    model_name="gpt-4",
    api_key=os.getenv("OPENAI_API_KEY")
)
```

### LangGraph Integration
```python
from langgraph.graph import StateGraph
from genie_graph import GenieGraphExecutor

executor = GenieGraphExecutor()
result = executor.execute(query)
```

### ChromaDB Integration
```python
import chromadb

client = chromadb.Client()
collection = client.get_or_create_collection(
    name="session_data",
    metadata={"hnsw:space": "cosine"}
)
```

---

## 🚀 Performance Characteristics

### Metrics

| Operation | Time | Notes |
|-----------|------|-------|
| App startup | 3-5s | Loads LLM models |
| Message send | 1-5s | Depends on LLM |
| Session load | 1-2s | Retrieves from DB |
| Session list | 200ms | Query ChromaDB |
| Vector embedding | 200-300ms | ONNX model |

### Storage

| Item | Size | Notes |
|------|------|-------|
| Environment | ~1.5GB | Python packages |
| Per message | ~1KB | Including metadata |
| ONNX model | ~79MB | Embeddings model |
| Index | Depends | Grows with sessions |

---

## 🔐 Security Considerations

### Current Implementation
- ✅ Local storage only (no cloud)
- ✅ No authentication (app-level)
- ✅ SQLite database (default)
- ✅ Environment variables for secrets

### Recommendations
- Implement user authentication if multi-user
- Encrypt sensitive data at rest
- Add access controls per session
- Regular security audits
- Backup critical sessions

---

## 🛠️ Configuration Options

### Customize MemorySystem
```python
memory = MemorySystem(
    persist_dir="./custom_location"
)
```

### Customize Session Limit
```python
# In streamlit_app_langgraph.py
sessions = memory.get_all_sessions(limit=20)  # Show 20 instead of 5
```

### ChromaDB Advanced Config
```python
collection = client.get_or_create_collection(
    name="sessions",
    metadata={
        "hnsw:space": "cosine",
        "hnsw:construction_ef": 200,
        "hnsw:M": 16
    }
)
```

---

## 📊 Code Structure

### Project Layout
```
genie_test/
├── streamlit_app_langgraph.py    # Main application
├── memory_system.py               # Session management
├── genie_graph.py                 # LangGraph engine
├── utils.py                       # Utilities
├── docs/                          # Documentation
├── tests/                         # Tests
└── validation/                    # Validation
```

### Key Classes

**MemorySystem** (`memory_system.py`)
- Manages conversation storage
- Handles session persistence
- Provides session retrieval

**GenieGraphExecutor** (`genie_graph.py`)
- Executes LangGraph nodes
- Manages multi-step reasoning
- Coordinates with LLM

**StreamlitApp** (implicitly in `streamlit_app_langgraph.py`)
- Renders UI
- Handles user interactions
- Manages state

---

## 🔄 Data Flow Examples

### Creating a New Session
```
1. User asks question
2. App creates conversation_id
3. Message added to memory
4. ChromaDB stores message
5. Session created in long_term storage
6. Next restart: session appears in sidebar
```

### Loading a Session
```
1. App starts
2. Calls get_all_sessions()
3. ChromaDB queries recent sessions
4. Results displayed in sidebar
5. User clicks session
6. Calls get_session_messages(conversation_id)
7. Messages loaded and displayed
8. Can continue chatting
```

### Message Retrieval
```
1. Call get_session_messages(conv_id)
2. Query short_term_collection
3. Filter by conversation_id
4. Return messages with metadata
5. UI displays full conversation
```

---

## 🎯 Extension Points

### Add Features
1. **Export functionality** - Save sessions as JSON
2. **Search** - Find messages across sessions
3. **Tagging** - Tag sessions for organization
4. **Sharing** - Export and share conversations
5. **Analytics** - Analyze session patterns

### Modify Storage
1. Switch to PostgreSQL + pgvector
2. Add Redis caching layer
3. Implement cloud storage (S3)
4. Add encryption layer

### Enhance LLM
1. Support multiple LLM providers
2. Add local LLM support (Ollama)
3. Fine-tune on custom data
4. Add multi-model fallback

---

## 🧪 Testing

### Unit Tests
```bash
python tests/test_previous_sessions.py
```

### Integration Tests
```bash
python tests/test_previous_sessions_simulation.py
```

### Validation
```bash
python validation/validate_previous_sessions.py
```

### Examples
```bash
python tests/example_previous_sessions.py
```

---

## 📈 Monitoring & Debugging

### Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Monitor Memory
```bash
# Check session storage growth
watch -n 5 'du -sh memory_db/'
```

### Inspect Sessions
```python
from memory_system import MemorySystem
m = MemorySystem()
sessions = m.get_all_sessions(limit=100)
for s in sessions:
    print(s)
```

---

## 🚀 Performance Optimization

### Current Optimizations
- ✅ ONNX embeddings (fast inference)
- ✅ Local ChromaDB (no network latency)
- ✅ Lazy loading (load only needed data)
- ✅ Indexed queries (fast retrieval)

### Potential Improvements
- Add Redis caching layer
- Implement message batching
- Optimize vector search parameters
- Add query result caching

---

## 📚 Related Documentation

- **Quick Start:** QUICK_START.md
- **Setup:** SETUP.md
- **Features:** FEATURES.md
- **Code Examples:** tests/example_previous_sessions.py

---

**Status:** ✅ Complete  
**Last Updated:** April 21, 2026

