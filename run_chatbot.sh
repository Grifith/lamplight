#!/bin/bash

# Streamlit Chatbot Launcher
# This script activates the virtual environment and launches the Streamlit app

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

PORT="${1:-${PORT:-8501}}"

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
    echo -e "${YELLOW}Invalid port: ${PORT}. Please use a number between 1 and 65535.${NC}"
    exit 1
fi

free_port() {
    local port="$1"
    local pids

    pids="$(lsof -ti tcp:"$port" 2>/dev/null || true)"
    if [ -n "$pids" ]; then
        echo -e "${YELLOW}Port ${port} is in use. Stopping existing process(es): ${pids}${NC}"
        kill $pids 2>/dev/null || true
        sleep 1

        pids="$(lsof -ti tcp:"$port" 2>/dev/null || true)"
        if [ -n "$pids" ]; then
            echo -e "${YELLOW}Force stopping process(es) on port ${port}: ${pids}${NC}"
            kill -9 $pids 2>/dev/null || true
            sleep 1
        fi
    fi
}

echo -e "${BLUE}================================${NC}"
echo -e "${BLUE}Databricks Genie Streamlit Chat${NC}"
echo -e "${BLUE}================================${NC}"

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}Virtual environment not found. Creating...${NC}"
    python3 -m venv .venv --upgrade-deps
fi

# Activate virtual environment
echo -e "${YELLOW}Activating virtual environment...${NC}"
source .venv/bin/activate

# Install/update dependencies
echo -e "${YELLOW}Installing dependencies...${NC}"
pip install -r requirements.txt -q

# Free the selected port before launch
free_port "$PORT"

# Launch Streamlit app
echo -e "${GREEN}✓ Starting Streamlit app...${NC}"
echo -e "${BLUE}Opening http://localhost:${PORT} in your browser${NC}"
echo -e "${YELLOW}Press Ctrl+C to stop the server${NC}"
echo ""

python3 main.py --mode streamlit --port "$PORT"


