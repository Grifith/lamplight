# 🔧 Setup & Configuration Guide

**Complete setup instructions for Python 3.13 and environment configuration**

---

## 📋 Setup Overview

This guide covers:
- ✅ Python 3.13 environment activation
- ✅ Dependency installation
- ✅ Environment variables configuration
- ✅ Troubleshooting common issues

---

## 🐍 Python 3.13 Environment

### Activate Python 3.13
```bash
cd <repo-root>
source .venv_py313/bin/activate
```

### Verify Activation
```bash
python --version
# Output: Python 3.13.12
```

### Switch Between Environments

**Use Python 3.13 (Recommended):**
```bash
source .venv_py313/bin/activate
```

**Use Python 3.14 (Legacy):**
```bash
source .venv/bin/activate
```

**Deactivate Current:**
```bash
deactivate
```

---

## 📦 Dependencies

### View Installed Packages
```bash
pip list
```

### Key Packages
- **chromadb==1.5.8** - Vector database
- **streamlit==1.56.0** - Web UI
- **langgraph==1.1.9** - Graph execution
- **langchain==1.2.15** - LLM framework
- **openai==2.32.0** - OpenAI API
- **pandas==3.0.2** - Data processing

### Install/Update Dependencies
```bash
source .venv_py313/bin/activate
pip install -r requirements.txt
```

---

## 🔐 Environment Variables

### Create .env File
```bash
cp env.template .env
```

### Required Variables
```env
# Example .env file
GENIE_SPACE_ID=your_space_id_here
OPENAI_API_KEY=your_api_key_here
# Add other variables as needed
```

### Environment Variables Reference

| Variable | Purpose | Required |
|----------|---------|----------|
| `GENIE_SPACE_ID` | Databricks Space ID | Yes |
| `OPENAI_API_KEY` | OpenAI API key | Yes |
| Other API keys | Service credentials | As needed |

---

## ⚙️ Configuration Files

### requirements.txt
```bash
# Lists all Python dependencies
# Install with: pip install -r requirements.txt
```

### .env
```bash
# Local environment variables
# Create from env.template
```

### .gitignore
```bash
# Files to ignore in version control
# Includes: .env, __pycache__, *.pyc, etc.
```

---

## ✅ Verification

### Step 1: Check Python Version
```bash
python --version
# Should show: Python 3.13.12
```

### Step 2: Verify ChromaDB
```bash
python -c "import chromadb; print(chromadb.__version__)"
# Should show: 1.5.8
```

### Step 3: Validate Installation
```bash
python validation/validate_previous_sessions.py
# Should show: ✅ ALL VALIDATIONS PASSED!
```

### Step 4: Run Tests
```bash
# Run all suites at once
python tests/run_all_tests.py

# Or run each suite individually
python tests/test_genie_client.py      # Genie API client  (14 tests)
python tests/test_memory_system.py     # ChromaDB memory   (20 tests)
python tests/test_genie_graph.py       # LangGraph engine  (27 tests)
python tests/test_utils.py             # Utilities         (13 tests)
python tests/test_main.py              # CLI entry point   (11 tests)
```

---

## 🐛 Troubleshooting

### "Python command not found"
**Problem:** Shell can't find Python  
**Solution:** Activate the environment first
```bash
source .venv_py313/bin/activate
```

### "ChromaDB import error"
**Problem:** ChromaDB not loading  
**Solution:** Verify Python 3.13 and reinstall
```bash
python --version  # Should be 3.13.12
pip install chromadb==1.5.8
```

### "Still using Python 3.14"
**Problem:** Old environment still active  
**Solution:** Deactivate and reactivate
```bash
deactivate
source .venv_py313/bin/activate
```

### "Module not found"
**Problem:** Dependency missing  
**Solution:** Reinstall dependencies
```bash
pip install -r requirements.txt
```

### "Sessions not saving"
**Problem:** Memory database issues  
**Solution:** Check permissions and disk space
```bash
ls -la memory_db/          # Check directory exists
du -sh memory_db/          # Check disk usage
```

### "App won't start"
**Problem:** Port 8501 already in use  
**Solution:** Use different port
```bash
streamlit run streamlit_app_langgraph.py --server.port 8502
```

---

## 📊 Environment Information

### Current Setup
- **Python:** 3.13.12 ✅
- **ChromaDB:** 1.5.8 ✅
- **Streamlit:** 1.56.0 ✅
- **LangGraph:** 1.1.9 ✅

### Disk Usage
```bash
du -sh .venv_py313/        # Environment size (~1.5GB)
du -sh memory_db/          # Session storage size
du -sh docs/               # Documentation size
```

### Memory Usage
Monitor application memory:
```bash
# On macOS:
top -o MEM
# Look for streamlit or python processes
```

---

## 🔄 Starting Fresh

### Clean Installation
```bash
# Remove environment and reinstall
rm -rf .venv_py313
python3.13 -m venv .venv_py313
source .venv_py313/bin/activate
pip install -r requirements.txt
```

### Clear Sessions
```bash
rm -rf memory_db/
```

### Reset Configuration
```bash
rm .env
cp env.template .env
# Edit .env with your values
```

---

## 💡 Tips & Tricks

### Quick Activation Alias
Add to `~/.zshrc`:
```bash
alias activate_py313='source <repo-root>/.venv_py313/bin/activate'
```

Then use:
```bash
activate_py313
```

### One-Command Startup
```bash
source .venv_py313/bin/activate && streamlit run streamlit_app_langgraph.py
```

### Monitor Session Storage
```bash
watch -n 1 'du -sh memory_db/'  # Update every 1 second
```

---

## 🎯 Configuration Best Practices

1. **Never commit .env to git** - Use env.template instead
2. **Keep API keys secure** - Use environment variables
3. **Regular backups** - Backup memory_db/ folder
4. **Monitor disk space** - Sessions grow over time
5. **Update dependencies** - Keep packages current

---

## 📞 Need Help?

- **Quick questions?** → See QUICK_START.md
- **Feature help?** → See FEATURES.md
- **Technical details?** → See ARCHITECTURE.md
- **Code examples?** → See tests/example_previous_sessions.py

---

**Status:** ✅ Complete  
**Last Updated:** April 21, 2026


