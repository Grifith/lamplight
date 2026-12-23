# 🚀 Quick Start Guide

**Get up and running in 5 minutes**

---

## ⚡ Installation & Setup

### 1. Activate Python 3.13
```bash
cd <repo-root>
source .venv_py313/bin/activate
```

### 2. Verify Setup
```bash
# Check Python version
python --version  # Should show 3.13.12

# Check ChromaDB
python -c "import chromadb; print(chromadb.__version__)"  # Should show 1.5.8

# Validate installation
python validation/validate_previous_sessions.py
```

### 3. Run the App
```bash
streamlit run streamlit_app_langgraph.py
```

The app will open at `http://localhost:8501`

---

## 💬 Using Previous Sessions Feature

### First Time
1. Ask a question in the chat
2. Get a response
3. Close the app (Ctrl+C)

### Restart the App
```bash
streamlit run streamlit_app_langgraph.py
```

### Load Previous Conversation
1. Look in the sidebar under **📜 Previous Sessions**
2. Click any session to restore it
3. All messages will be restored
4. Continue chatting from where you left off

---

## 🧪 Testing

### Run All Validation
```bash
python validation/validate_previous_sessions.py
```

### Run Test Suite
```bash
python tests/test_previous_sessions.py
python tests/test_previous_sessions_simulation.py
```

### See Code Examples
```bash
python tests/example_previous_sessions.py
```

---

## 📁 Project Structure

```
genie_test/
├── streamlit_app_langgraph.py    ← Main application
├── memory_system.py               ← Session management
├── genie_graph.py                 ← LangGraph engine
├── docs/                          ← Documentation
├── tests/                         ← Tests & examples
├── validation/                    ← Validation scripts
└── memory_db/                     ← Session storage (auto-created)
```

---

## ❓ Common Questions

**Q: Will my sessions be saved?**  
A: Yes, automatically! Sessions persist to `./memory_db/`

**Q: Do I need to do anything special?**  
A: No, it just works! Messages auto-save.

**Q: Where are sessions stored?**  
A: In `./memory_db/` directory

**Q: Can I delete sessions?**  
A: Yes: `rm -rf memory_db/`

**Q: Not working?**  
A: See `SETUP.md` - Troubleshooting section

---

## 🎯 Next Steps

1. **Read:** `SETUP.md` - Complete setup guide
2. **Learn:** `FEATURES.md` - Feature documentation
3. **Understand:** `ARCHITECTURE.md` - How it works

---

## 📞 Quick Reference

| Command | Purpose |
|---------|---------|
| `source .venv_py313/bin/activate` | Activate Python 3.13 |
| `streamlit run streamlit_app_langgraph.py` | Run the app |
| `python validation/validate_previous_sessions.py` | Validate setup |
| `python tests/test_previous_sessions.py` | Run tests |
| `rm -rf memory_db/` | Clear all sessions |

---

**Status:** ✅ Ready to use  
**Date:** April 21, 2026

