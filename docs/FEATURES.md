# 💬 Previous Sessions Feature

**Complete guide to the Previous Sessions feature**

---

## 📝 Overview

The Previous Sessions feature allows you to:
- ✅ Save conversations automatically
- ✅ Load previous sessions with one click
- ✅ Restore full conversation context
- ✅ Continue analysis from where you left off

---

## 🚀 How It Works

### Auto-Save (Behind the Scenes)
```
User Input → Streamlit → Memory System → ChromaDB Storage
                           ↓
                        Auto-saved
```

### Session Storage
Sessions are stored in `./memory_db/` with:
- Conversation ID (unique identifier)
- All messages (user & assistant)
- Timestamps (when messages were sent)
- Message count (total messages)
- Session metadata

---

## 💾 Using the Feature

### First Conversation
1. Start the app
2. Ask a question
3. Get a response
4. Messages auto-save

### Restarting the App
```bash
# Close the app
Ctrl+C

# Run again
streamlit run streamlit_app_langgraph.py
```

### Loading a Previous Session
1. Look in sidebar under **📜 Previous Sessions**
2. Click any session button
3. All messages restore instantly
4. Continue chatting

---

## 🎯 Feature Details

### What Gets Saved

| Item | Details |
|------|---------|
| **Conversation ID** | Unique identifier |
| **Messages** | All user & assistant messages |
| **Timestamps** | When each message was sent |
| **Message Count** | Total messages in session |
| **Session Metadata** | Start time, duration, tags |

### Where It's Stored
```
memory_db/
├── chroma.sqlite3           (Database)
├── chroma_embeddings/       (Vector embeddings)
└── session_data/            (Session information)
```

### How Long Sessions Last
- **Duration:** Indefinite (until manually deleted)
- **Storage:** Local disk (no cloud upload)
- **Access:** Only visible in this app instance
- **Privacy:** Completely local and private

---

## 🔧 API Reference

### Get All Sessions
```python
from memory_system import MemorySystem

memory = MemorySystem()

# Get last 5 sessions
sessions = memory.get_all_sessions(limit=5)

# Result format:
# [
#   {
#     "conversation_id": "abc123...",
#     "message_count": 12,
#     "last_updated": "2026-04-21T19:30:00",
#     "first_message": "Hello..."
#   },
#   ...
# ]
```

### Get Session Messages
```python
# Get all messages from a session
messages = memory.get_session_messages(conversation_id)

# Result format:
# [
#   {
#     "id": "msg001",
#     "content": "What is...",
#     "metadata": {"type": "user_query", ...},
#     "timestamp": "2026-04-21T19:30:01"
#   },
#   ...
# ]
```

### Get Session Summary
```python
# Get session statistics
summary = memory.get_session_summary(conversation_id)

# Result format:
# {
#   "conversation_id": "abc123...",
#   "message_count": 12,
#   "user_messages": 6,
#   "assistant_messages": 6,
#   "first_message": "What is...",
#   "first_timestamp": "2026-04-21T19:30:00",
#   "last_updated": "2026-04-21T19:45:30"
# }
```

---

## 📊 Configuration

### Show More Sessions
Edit `streamlit_app_langgraph.py` and find:
```python
previous_sessions = memory.get_all_sessions(limit=5)
```

Change `5` to desired number (e.g., `10`, `20`)

### Change Storage Location
```python
memory = MemorySystem(persist_dir="./custom_location")
```

---

## 🎯 Use Cases

### Daily Analysis
- Day 1: Explore data → Session A created
- Day 2: Load Session A → Continue from yesterday
- Weeks later: Review all sessions

### Multi-week Projects
- Week 1: Exploratory analysis → Session A
- Week 2: Deep dive → Session B
- Week 3: Synthesis → Load A & B
- Week 4: Present findings → Reference conversations

### Team Collaboration
- Team member 1: Creates Session A
- Team member 2: Loads Session A
- Team member 2: Continues analysis → Session B
- Team shares insights → Full history preserved

---

## ❓ FAQ

**Q: Will my sessions be saved automatically?**  
A: Yes! No action required. Messages auto-save.

**Q: Do I lose sessions after restart?**  
A: No. Sessions persist indefinitely until deleted.

**Q: How many sessions can I have?**  
A: Unlimited. UI shows latest 5 (configurable).

**Q: Can I delete a session?**  
A: Yes. Delete `memory_db/` to clear all sessions.

**Q: Where are sessions stored?**  
A: In `./memory_db/` directory locally.

**Q: Can I export a session?**  
A: See ARCHITECTURE.md for export options.

**Q: Are sessions encrypted?**  
A: Sessions are local. Add encryption if needed.

**Q: What if I want to start fresh?**  
A: Run: `rm -rf memory_db/`

**Q: How much storage do sessions use?**  
A: ~1KB per message average.

**Q: Can multiple users share sessions?**  
A: Sessions are app-instance local. Share manually if needed.

---

## 🔍 Monitoring Sessions

### Check Storage Size
```bash
du -sh memory_db/
```

### List Available Sessions
```bash
python tests/example_previous_sessions.py
```

### View Session Details
```python
from memory_system import MemorySystem

memory = MemorySystem()
sessions = memory.get_all_sessions(limit=10)

for session in sessions:
    print(f"ID: {session['conversation_id']}")
    print(f"Messages: {session['message_count']}")
    print(f"Last updated: {session['last_updated']}")
    print()
```

---

## 🎊 Best Practices

1. **Regular Backups** - Backup `memory_db/` folder
2. **Monitor Storage** - Check disk usage regularly
3. **Organize Sessions** - Use meaningful first messages
4. **Export Important** - Export key sessions for archive
5. **Clean Up** - Delete old sessions as needed

---

## 📚 Related Documentation

- **Quick Start:** QUICK_START.md
- **Setup:** SETUP.md
- **Architecture:** ARCHITECTURE.md
- **Code Examples:** tests/example_previous_sessions.py

---

**Status:** ✅ Feature Complete  
**Last Updated:** April 21, 2026

