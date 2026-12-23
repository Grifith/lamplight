# Scripts

Utility scripts for running and managing the Genie reasoning agent system.

## Available Scripts

### Application Scripts
- `run_chatbot.sh` - Start the Streamlit chatbot UI (located in root)
- `start_streamlit.sh` - Alternative Streamlit launcher

### MLflow UI Scripts
- `start_mlflow_local.sh` - Start MLflow UI with local database (recommended)
- `start_mlflow_ui.sh` - Alternative MLflow UI launcher

### Sanitization (Private - Not Committed)
- `sanitize_for_public.sh` - **[NOT COMMITTED]** Contains company-specific patterns
- `sanitize_template.sh` - **[SAFE TO COMMIT]** Template for creating sanitization script

## Usage

### Start Streamlit App
```bash
cd ..
./run_chatbot.sh
# or
./scripts/start_streamlit.sh
```
Opens the web UI at http://localhost:8501

### Start MLflow UI
```bash
./scripts/start_mlflow_local.sh
```
Opens MLflow UI at http://127.0.0.1:5000

This version explicitly unsets Databricks environment variables to ensure it uses the local `mlflow.db` database.

### Configure Environment Variables
Create a `.env` file in the root directory:
```bash
cp env.template .env
# Edit .env with your configuration
```

Required variables:
- `DATABRICKS_PROFILE`
- `GENIE_SPACE_ID`
- `LLM_MODEL_NAME`

## Sanitization for Public Release

### Setup (One-time)
```bash
# Copy template and customize with your company-specific terms
cp sanitize_template.sh sanitize_for_public.sh

# Edit the patterns in sanitize_for_public.sh
# Replace YOUR-COMPANY-* placeholders with actual terms to sanitize
nano sanitize_for_public.sh
```

### Run Sanitization
```bash
# Creates backup and sanitizes all files
./sanitize_for_public.sh
```

**Important Notes:**
- `sanitize_for_public.sh` is in `.gitignore` (contains sensitive search patterns)
- `sanitize_template.sh` is safe to commit (only has placeholders)
- Always creates backup before making changes
- Review changes with `git diff` before committing

## Configuration

All scripts activate the virtual environment (`.venv`) automatically.

Ensure your `.env` file contains:
- `DATABRICKS_PROFILE`
- `GENIE_SPACE_ID`
- `LLM_MODEL_NAME`
- `DATABRICKS_HOST` (optional)
- `DATABRICKS_TOKEN` (optional)

See `env.template` for reference.

## Security

**Files NOT committed to git:**
- `sanitize_for_public.sh` - Contains company-specific identifiers
- Any `*_sanitize_*.sh` files
- Backup directories created during sanitization

**Files safe to commit:**
- `sanitize_template.sh` - Generic template with placeholders
- All other scripts in this directory