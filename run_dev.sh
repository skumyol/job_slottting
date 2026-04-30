#!/bin/bash
# Development runner - starts both backend and frontend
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

echo "Starting Job Intelligence Engine (dev mode)..."
echo ""

# Start backend in background
BACKEND_PORT=8765
echo "[1/2] Starting FastAPI backend on port ${BACKEND_PORT}..."
PORT=${BACKEND_PORT} python api/main.py &
BACKEND_PID=$!

# Wait for backend to start
sleep 3

# Start frontend
FRONTEND_PORT=3456
echo "[2/2] Starting Next.js frontend on port ${FRONTEND_PORT}..."
cd web/my-app
npx next dev -p ${FRONTEND_PORT} &
FRONTEND_PID=$!

echo ""
echo "Backend: http://localhost:${BACKEND_PORT}"
echo "Frontend: http://localhost:${FRONTEND_PORT}"
echo "API docs: http://localhost:${BACKEND_PORT}/docs"
echo ""
echo ""
echo "Press Ctrl+C to stop both services"
echo ""

# Wait for both
wait $BACKEND_PID $FRONTEND_PID
