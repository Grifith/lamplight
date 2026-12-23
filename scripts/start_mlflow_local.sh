#!/bin/bash
# Start MLflow UI locally with no authentication

cd "$(dirname "$0")"
source .venv/bin/activate

# Unset any Databricks/MLflow environment variables that might interfere
unset DATABRICKS_HOST
unset DATABRICKS_TOKEN
unset MLFLOW_TRACKING_URI
unset MLFLOW_REGISTRY_URI

# Set local backend store
export MLFLOW_BACKEND_STORE_URI="sqlite:///$(pwd)/mlflow.db"

echo "=================================================="
echo "Starting LOCAL MLflow UI (no authentication)"
echo "=================================================="
echo "Backend Store: $MLFLOW_BACKEND_STORE_URI"
echo ""
echo "🌐 Access at: http://127.0.0.1:5000"
echo ""
echo "Press Ctrl+C to stop"
echo "=================================================="
echo ""

# Start MLflow UI on localhost only
mlflow ui \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --port 5000 \
  --host 127.0.0.1
