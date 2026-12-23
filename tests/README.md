# Test Suite

This folder contains all test and diagnostic scripts for the Genie reasoning agent system.

## Test Files

### Unit Tests
- `test_genie_client.py` - Tests for Genie API client
- `test_genie_graph.py` - Tests for LangGraph execution
- `test_key_insights_task.py` - Tests for key insights pipeline
- `test_memory_system.py` - Tests for memory persistence
- `test_planner.py` - Tests for LLM planner
- `test_utils.py` - Tests for utility functions
- `test_main.py` - Main test suite runner
- `test_system.py` - System integration tests

### Session/Memory Tests
- `test_previous_sessions.py` - Previous session recall tests
- `test_previous_sessions_simulation.py` - Session simulation tests
- `example_previous_sessions.py` - Example session data
- `verify_memory_system.py` - Memory system validation

### MLflow Tests
- `test_mlflow_access.py` - MLflow endpoint connectivity tests
- `test_mlflow_location.py` - MLflow tracking URI tests

### Diagnostic Tools
- `diagnose_reasoning_agent.py` - Full reasoning agent diagnostics
- `diagnose_config.py` - Configuration validation
- `check_query_result.py` - Statement result fetching test
- `debug_query.py` - Query execution debugging
- `test_statement_fetch.py` - Statement API test utility

### Test Runner
- `run_all_tests.py` - Executes all test suites

## Usage

### Run All Tests
```bash
source ../.venv/bin/activate
python run_all_tests.py
```

### Run Specific Test
```bash
python test_genie_client.py
python test_memory_system.py
```

### Run Diagnostics
```bash
# Full reasoning agent diagnostic
python diagnose_reasoning_agent.py

# Configuration check
python diagnose_config.py

# Check specific query result
python check_query_result.py <statement_id>
```

### Debug Query Execution
```bash
python debug_query.py "Your question here"
```

## Test Data

Test files may create temporary data in:
- `../memory_db/` - Test memory database
- `../mlflow.db` - MLflow tracking data
- `../logs/` - Execution logs

## Adding New Tests

1. Create test file: `test_<feature>.py`
2. Use pytest or unittest framework
3. Add imports: `import sys; sys.path.insert(0, '..')`
4. Document test coverage in this README