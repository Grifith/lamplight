# Query Results Not Showing - Troubleshooting Guide

## Problem Summary
Queries are executed successfully but results show as 0 rows in the Streamlit UI.

## Root Cause Analysis

### The Issue
The logs show queries with `"status": "FAILED"` and `"row_count": 0`. Investigation revealed:

1. **Workspace Mismatch**: Queries are executed in one Databricks workspace but results are fetched from another
2. **Profile Configuration**: The code defaults to "DEFAULT" profile (<other-workspace> workspace) instead of "my_profile" profile (<target-workspace> workspace)
3. **Statement IDs are workspace-specific**: A statement ID from <target-workspace> cannot be fetched from <other-workspace>

### Verification
When using the correct profile (`my_profile`):
- Workspace: `https://<your-workspace>.cloud.databricks.com`
- Statement fetch: ✅ SUCCESS with data

When using wrong profile (`DEFAULT`):
- Workspace: `https://<your-workspace>.cloud.databricks.com`
- Statement fetch: ❌ 400 Bad Request

## Solution

### Step 1: Verify .env File
Your `.env` file MUST contain:
```bash
DATABRICKS_PROFILE=my_profile
GENIE_SPACE_ID=<your-space-id>
LLM_MODEL_NAME=<your-model>
```

### Step 2: Run Diagnostics
Before starting the Streamlit app, run:
```bash
source .venv/bin/activate
python diagnose_config.py
```

Expected output:
```
✓ DATABRICKS_PROFILE=my_profile
📍 Workspace: <target-workspace>
✅ Using CORRECT workspace (<target-workspace> with my_profile)
```

### Step 3: Verify Streamlit App Loads .env
When you start the Streamlit app with:
```bash
streamlit run streamlit_app_langgraph.py
```

Check the console output for:
```
✅ Loaded .env file from: <repo-root>/.env
✅ Space ID from .env: <your-space-id>
```

If you see:
```
⚠️ .env file not found at: <repo-root>/.env
```
Then the .env file path is wrong or inaccessible.

### Step 4: Check Sidebar in Streamlit
After clicking "Load Configuration" in the sidebar, verify:
- **Profile**: Should show `my_profile`
- **Workspace**: Should show `<target-workspace>`
- **Full URL**: Should be `https://<your-workspace>.cloud.databricks.com`

## Code Flow

### Execution Path (Creating Queries)
1. `streamlit_app_langgraph.py` loads `.env` at startup (lines 10-17)
2. User clicks "Load Configuration" → calls `load_configuration()`
3. `load_configuration()` reads `DATABRICKS_PROFILE` from environment
4. Creates `GenieGraphExecutor` and calls `executor.initialize_config()`
5. `executor.initialize_config()` reads same `DATABRICKS_PROFILE`
6. Executor uses `self.workspace_url` to call Genie API
7. Genie API executes queries and returns statement IDs

### Fetching Path (Retrieving Results)
1. `display_raw_genie_response()` calls `fetch_statement_result(statement_id)`
2. `fetch_statement_result()` uses `st.session_state.workspace_url` and `st.session_state.api_token`
3. Makes GET request to `/api/2.0/sql/statements/{statement_id}`
4. Parses response and extracts `data_array` from `result`
5. Builds pandas DataFrame from data and column schema

### Key Point
Both paths use the same configuration source (environment variable `DATABRICKS_PROFILE`), so if .env is loaded correctly, they should both use the same workspace.

## Debug Enhancements Added

### In `streamlit_app_langgraph.py`:

1. **Query results expander expanded by default** (line 494)
2. **Extensive debug logging** in `fetch_statement_result()`
3. **Error messages shown in UI** when queries fail
4. **Profile diagnostic** shown in sidebar
5. **Full workspace URL** displayed in sidebar

### Log Output
Check the Streamlit console for:
```
INFO:root:Processing Genie response with 1 attachments
INFO:root:Attachment 0: keys=['query', 'text']
INFO:root:  - Found query with statement_id: 01f14ea1-451c...
INFO:root:Statement 01f14ea1... - Status: SUCCEEDED
INFO:root:  result keys: ['chunk_index', 'row_offset', 'row_count', 'data_array']
INFO:root:  col_names found: 20
INFO:root:  data type: <class 'list'>, length: 1
INFO:root:  ✓ Built DataFrame with 1 rows
INFO:root:  ✓ Displayed dataframe with 1 rows
```

## Testing

### Quick Test
```bash
# Activate venv
source .venv/bin/activate

# Run diagnostics
python diagnose_config.py

# Should show:
# ✅ Using CORRECT workspace (<target-workspace> with my_profile)
```

### Full Test
1. Start Streamlit: `streamlit run streamlit_app_langgraph.py`
2. Check console for "✅ Loaded .env file"
3. Click "Load Configuration" in sidebar
4. Verify workspace shows "<target-workspace>"
5. Ask a query
6. Check console logs for debug output
7. Results should now appear in "📈 Query Result Tables" section (expanded by default)

## Common Issues

### Issue: .env not loaded
**Symptom**: Console shows "⚠️ .env file not found"
**Solution**: Verify file exists at project root and is named `.env` (not `.env.txt`)

### Issue: Wrong profile used
**Symptom**: Sidebar shows "<other-workspace>" workspace
**Solution**: Add `DATABRICKS_PROFILE=my_profile` to `.env` file

### Issue: Queries fail with 400 error
**Symptom**: "Bad Request" errors in logs
**Solution**: Workspace mismatch - verify both execution and fetching use same workspace

### Issue: Empty results despite successful query
**Symptom**: Status shows SUCCESS but 0 rows
**Solution**: Check if data is in `data_array` or needs chunk fetch (check logs)

## Files Modified
- `streamlit_app_langgraph.py`: Added debug logging, UI improvements, diagnostics
- Created: `diagnose_config.py`, `test_statement_fetch.py`, `debug_query.py`
