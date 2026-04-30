#!/bin/bash
# Production runner - starts backend only (frontend served by Vercel)
set -e

# Activate backend venv
if [ -d "backend/bin" ]; then
    source backend/bin/activate
elif [ -d "backend/Scripts" ]; then
    source backend/Scripts/activate
fi

# Load environment variables
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

BACKEND_PORT=${PORT:-8765}

# Check flag
if [ "$1" == "--check" ]; then
    # Check if server is running
    if curl -s http://localhost:${BACKEND_PORT}/health > /dev/null 2>&1; then
        echo "Server is running on port ${BACKEND_PORT}"
        exit 0
    else
        echo "Server is not running on port ${BACKEND_PORT}"
        exit 1
    fi
fi

echo "Starting Job Intelligence API (production mode) on port ${BACKEND_PORT}..."
PORT=${BACKEND_PORT} python api/main.py
