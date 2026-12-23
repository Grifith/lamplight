# End-to-End Test: Verify Execution and Fetching Use Same Workspace

## Quick Verification Steps

### 1. Check Your .env File Contains:
```bash
DATABRICKS_PROFILE=my_profile
```

### 2. Run Diagnostic
```bash
source .venv/bin/activate
python diagnose_config.py
```

Expected:
```
✅ Using CORRECT workspace (<target-workspace> with my_profile)
```

### 3. Start Streamlit and Monitor Console
```bash
streamlit run streamlit_app_langgraph.py
```

Look for these lines in the console output:
```
✅ Loaded .env file from: <repo-root>/.env
✅ Space ID from .env: <your-space-id>
```

### 4. In Streamlit UI
1. Click "Load Configuration" button in sidebar
2. Check sidebar shows:
   - Profile: `my_profile`
   - Workspace: `<target-workspace>`
   - Full URL: `https://<your-workspace>.cloud.databricks.com`

### 5. Ask a Test Query
Example: "Show me the summary for last month"

### 6. Watch Console for Debug Logs

**During Execution (Genie Call):**
```
🔴 STEP 5: GENIE EXECUTION
✓ Sending to Genie API...
  - Workspace: <target-workspace>
  - Space ID: <space-id>...
```

**During Fetching (Results):**
```
INFO:root:Processing Genie response with 1 attachments
INFO:root:Attachment 0: Processing query with statement_id=01f14ea1...
INFO:root:Statement 01f14ea1... - Status: SUCCEEDED
INFO:root:  result keys: ['chunk_index', 'row_offset', 'row_count', 'data_array']
INFO:root:  data type: <class 'list'>, length: 1
INFO:root:  ✓ Built DataFrame with 1 rows
INFO:root:  ✓ Displayed dataframe with 1 rows
```

### 7. Verify Results in UI
- The "📈 Query Result Tables" section should be **expanded by default**
- You should see a pandas DataFrame with your data
- Row count should be > 0

## What to Check If It Still Fails

### Console Shows Wrong Workspace
If you see `<other-workspace>` instead of `<target-workspace>`:
- ❌ Your .env file is NOT being loaded or doesn't have `DATABRICKS_PROFILE=my_profile`
- Check the very first line of Streamlit console output
- Should say "✅ Loaded .env file from: ..."
- NOT "⚠️ .env file not found"

### 400 Bad Request Errors
If logs show:
```
Failed to fetch statement 01f14ea1...: 400 Client Error: Bad Request
```
This means:
- Execution used one workspace
- Fetching used a different workspace
- Statement ID from workspace A doesn't exist in workspace B

### Empty Results But No Error
If Status shows "SUCCEEDED" but still 0 rows:
```
INFO:root:Statement 01f14ea1... - Status: SUCCEEDED
INFO:root:  data type: <class 'list'>, length: 0
```
This means the query actually returned no data (not an error - just empty result set)

### Query Shows "FAILED" Status
If logs show:
```
INFO:root:Statement 01f14ea1... - Status: FAILED
⚠️ Query 01f14ea1... status: FAILED
Error: <error message>
```
This means the SQL query itself failed (syntax error, table not found, permissions, etc.)
- Check the SQL query in the "🗄️ SQL Queries Executed" section
- Look at the error message for details

## Summary

✅ **Both execution and fetching are correct when:**
1. Console shows ".env loaded" at startup
2. Sidebar shows "<target-workspace>" workspace
3. Console logs show same workspace for both execution and fetching
4. Results appear in UI with row count > 0

❌ **There's a configuration issue if:**
1. Console shows ".env not found"
2. Sidebar shows "<other-workspace>" workspace
3. 400 errors when fetching results
4. Workspace names don't match between execution and fetching