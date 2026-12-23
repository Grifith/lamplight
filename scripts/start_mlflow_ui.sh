#!/bin/bash
# Start MLflow UI locally to view tracking data

# Activate virtual environment
source .venv/bin/activate

# Set the backend store (your mlflow.db file)
export MLFLOW_BACKEND_STORE_URI="sqlite:///$(pwd)/mlflow.db"

echo "Starting MLflow UI..."
echo "Backend Store: $MLFLOW_BACKEND_STORE_URI"
echo ""
echo "Access MLflow UI at: http://localhost:5000"
echo "Press Ctrl+C to stop"
echo ""

# Start MLflow UI with no authentication
mlflow ui --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --port 5000 \
  --host 127.0.0.1 \
  --gunicorn-opts "--timeout 120"