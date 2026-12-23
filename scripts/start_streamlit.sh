#\!/bin/bash
# Start Streamlit app

cd "$(dirname "$0")/.."
source .venv/bin/activate

echo "Starting Streamlit Genie Chat..."
streamlit run streamlit_app_langgraph.py
