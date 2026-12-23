# 👨‍💻 Development Guide

**For developers working on the codebase**

---

## 🎯 Development Overview

This guide covers:
- ✅ Code organization and structure
- ✅ Making changes to the codebase
- ✅ Testing your changes
- ✅ Understanding the implementation

---

## 🏗️ Project Structure

### Core Files
```
streamlit_app_langgraph.py    # Main Streamlit app
memory_system.py               # Session management
genie_graph.py                 # LangGraph execution
genie_client.py                # Genie API client
utils.py                       # Utility functions
planner/                       # Reasoning agent
```

### Supporting Files
```
main.py                        # Python entry point
cli.py                         # Reasoning agent CLI
examples/                      # Standalone scripts (demo, reports, analysis)
```

---

## 📝 Code Examples

### Get All Sessions
```python
from memory_system import MemorySystem

memory = MemorySystem()
sessions = memory.get_all_sessions(limit=5)

for session in sessions:
    print(f"Session: {session['conversation_id']}")
    print(f"Messages: {session['message_count']}")
    print(f"Last updated: {session['last_updated']}")
```

### Get Session Messages
```python
messages = memory.get_session_messages(conversation_id)

for msg in messages:
    print(f"[{msg['metadata']['type']}] {msg['content']}")
    print(f"Time: {msg['timestamp']}")
```

### Get Session Summary
```python
summary = memory.get_session_summary(conversation_id)

print(f"Total messages: {summary['message_count']}")
print(f"User messages: {summary['user_messages']}")
print(f"Assistant messages: {summary['assistant_messages']}")
```

### Add Message to Session
```python
memory.add_short_term_memory(
    content="Your message here",
    metadata={"type": "user_query", "role": "user"},
    memory_type="message"
)
```

---

## 🧪 Testing

### Test Suites (one per component)

| Suite | Component | Tests | Run |
|-------|-----------|-------|-----|
| `test_genie_client.py` | Genie API client | 14 | `python tests/test_genie_client.py` |
| `test_memory_system.py` | ChromaDB memory | 20 | `python tests/test_memory_system.py` |
| `test_genie_graph.py` | LangGraph engine | 27 | `python tests/test_genie_graph.py` |
| `test_utils.py` | Utilities | 13 | `python tests/test_utils.py` |
| `test_main.py` | CLI entry point | 11 | `python tests/test_main.py` |

### Run All Suites at Once
```bash
python tests/run_all_tests.py
```

Expected output:
```
=================================================================
  TEST RESULTS — ALL SUITES
=================================================================
  ✅ PASS  genie_client     14/14 passed
  ✅ PASS  memory_system    20/20 passed
  ✅ PASS  genie_graph      27/27 passed
  ✅ PASS  utils            13/13 passed
  ✅ PASS  main             11/11 passed
=================================================================
  Total: 85/85 passed  |  Failures: 0  |  Errors: 0
=================================================================
🎉  All suites passed.
```

### Run a Single Suite
```bash
python tests/test_genie_client.py
```

### Feature Validation
```bash
python validation/validate_previous_sessions.py
```

### See Working Examples
```bash
python tests/example_previous_sessions.py
```

---

## 🔧 Making Changes

### Add a New Feature

**1. Identify the component**
- UI change → Edit `streamlit_app_langgraph.py`
- Memory logic → Edit `memory_system.py`
- Graph logic → Edit `genie_graph.py`

**2. Implement the feature**
```python
# Example: Add new method to MemorySystem
def my_new_method(self, param):
    """Description of what this does"""
    # Implementation here
    pass
```

**3. Add tests**
```python
# In tests/test_previous_sessions.py
def test_my_new_feature():
    memory = MemorySystem()
    result = memory.my_new_method("param")
    assert result is not None
```

**4. Test thoroughly**
```bash
python tests/test_previous_sessions.py
python validation/validate_previous_sessions.py
```

### Modify Existing Code

**1. Understand current implementation**
- Read related documentation
- Review existing code
- Check test coverage

**2. Make minimal changes**
- Change only what's needed
- Keep backward compatibility
- Test before committing

**3. Run validation**
```bash
python validation/validate_previous_sessions.py
python tests/test_previous_sessions.py
```

---

## 📊 Code Patterns

### Pattern 1: Session Management
```python
from memory_system import MemorySystem

memory = MemorySystem()
memory.start_conversation("conversation_id")
# Conversation is now active
```

### Pattern 2: Message Storage
```python
memory.add_short_term_memory(
    content="message content",
    metadata={"type": "user_query"},
    memory_type="message"
)
```

### Pattern 3: Session Retrieval
```python
sessions = memory.get_all_sessions(limit=10)
for session in sessions:
    messages = memory.get_session_messages(session["conversation_id"])
```

---

## 🐛 Debugging

### Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Print Debug Info
```python
# In code
print(f"Debug: {variable_name}")

# Run with output
python my_script.py 2>&1 | grep Debug
```

### Inspect Variables
```python
from memory_system import MemorySystem

memory = MemorySystem()
sessions = memory.get_all_sessions()
print(f"Sessions: {sessions}")
print(f"Type: {type(sessions)}")
print(f"Count: {len(sessions)}")
```

### Check Storage
```bash
# Check database
ls -la memory_db/
du -sh memory_db/

# Inspect ChromaDB
python -c "import chromadb; print(chromadb.__version__)"
```

---

## 🔄 Git Workflow

### Before Making Changes
```bash
git status              # Check status
git pull                # Get latest
git branch -a           # List branches
```

### Making Changes
```bash
git checkout -b feature/my-feature  # Create feature branch
# Make changes
git add .
git commit -m "Add my feature"
git push origin feature/my-feature
```

### After Changes
```bash
git log --oneline               # See commit history
git diff main                   # See differences
git status                      # Check status
```

---

## 📈 Performance Considerations

### Optimize Queries
```python
# ❌ Slow - Multiple queries
for session in memory.get_all_sessions(limit=100):
    messages = memory.get_session_messages(session["id"])

# ✅ Fast - Single batch query
sessions = memory.get_all_sessions(limit=100)
```

### Cache Results
```python
# Cache expensive queries
import functools

@functools.lru_cache(maxsize=128)
def get_session_summary(conv_id):
    return memory.get_session_summary(conv_id)
```

### Monitor Performance
```bash
# Monitor CPU usage
top -o CPU

# Monitor memory
top -o MEM

# Monitor disk I/O
iotop
```

---

## 🔐 Security Guidelines

### Protect Secrets
- ✅ Never commit `.env` file
- ✅ Use environment variables
- ✅ Use `env.template` as template

### Input Validation
```python
# Validate user input
if not isinstance(conversation_id, str):
    raise ValueError("conversation_id must be string")

if len(conversation_id) == 0:
    raise ValueError("conversation_id cannot be empty")
```

### Error Handling
```python
try:
    result = memory.get_session_messages(conv_id)
except Exception as e:
    logging.error(f"Error: {e}")
    return None
```

---

## 📚 Code Style

### Naming Conventions
```python
# Functions: snake_case
def get_all_sessions():
    pass

# Classes: PascalCase
class MemorySystem:
    pass

# Constants: UPPER_CASE
MAX_SESSIONS = 100
```

### Docstrings
```python
def my_function(param1, param2):
    """
    Short description.
    
    Longer description if needed.
    
    Args:
        param1: Description
        param2: Description
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When something is wrong
    """
    pass
```

### Comments
```python
# Use comments for WHY, not WHAT
# ✅ Good
result = x * 2  # Double the value for averaging

# ❌ Bad  
result = x * 2  # Multiply x by 2
```

---

## 🚀 Deployment Checklist

Before deploying:
- [ ] All tests pass
- [ ] No debug code left
- [ ] Documentation updated
- [ ] Environment variables set
- [ ] Dependencies installed
- [ ] Validation script passes
- [ ] No breaking changes
- [ ] Backward compatible

---

## 📖 Development Resources

### Code Documentation
- **Memory System:** memory_system.py (lines 1-551)
- **Streamlit App:** streamlit_app_langgraph.py (lines 1-1017)
- **LangGraph:** genie_graph.py

### Test Files
- `tests/test_previous_sessions.py` - Feature tests
- `tests/test_previous_sessions_simulation.py` - Simulation tests
- `tests/example_previous_sessions.py` - Working examples

### Related Documentation
- **Quick Start:** QUICK_START.md
- **Setup:** SETUP.md
- **Features:** FEATURES.md
- **Architecture:** ARCHITECTURE.md

---

## 💡 Best Practices

1. **Write tests first** - TDD approach
2. **Keep functions small** - Single responsibility
3. **Use type hints** - For clarity
4. **Document changes** - Update docstrings
5. **Review code** - Before committing
6. **Test thoroughly** - All scenarios
7. **Keep it simple** - Don't over-engineer
8. **Version control** - Commit frequently

---

**Status:** ✅ Complete  
**Last Updated:** April 21, 2026


