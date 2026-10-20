#!/bin/bash
# DeepGuard One-Click Startup Script

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "=========================================================="
echo "           🛡️  STARTING DEEPGUARD SYSTEM  🛡️             "
echo "=========================================================="

# Check virtual environment
if [ ! -d "venv" ]; then
    echo "❌ Error: Virtual environment 'venv' not found."
    exit 1
fi

source venv/bin/activate

# Check model weights
if [ ! -f "deepguard_model_v2.keras" ]; then
    echo "❌ Error: Model weights 'deepguard_model_v2.keras' not found."
    exit 1
fi

echo "✅ Environment & Model verified."
echo "   - Backbone: MobileNetV2 Transfer Learning"
echo "   - Calibrated Threshold: 0.60"
echo "   - Explainable AI: Grad-CAM Enabled"
echo ""

# Function to clean up background processes on exit
cleanup() {
    echo ""
    echo "Shutting down DeepGuard servers..."
    kill $(jobs -p) 2>/dev/null
    exit
}
trap cleanup SIGINT SIGTERM EXIT

# 1. Start FastAPI Backend on port 8000
echo "🚀 Starting FastAPI Backend on http://127.0.0.1:8000..."
uvicorn main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

# Wait for backend to be ready
sleep 2

# 2. Start Vite Frontend on port 5173
echo "🚀 Starting React Frontend on http://localhost:5173..."
cd "$PROJECT_DIR/frontend"
npm run dev -- --host 127.0.0.1 --port 5173 &
FRONTEND_PID=$!

cd "$PROJECT_DIR"

echo ""
echo "=========================================================="
echo "   🎉 DeepGuard is running!"
echo "   👉 Web Interface:  http://localhost:5173"
echo "   👉 API Docs / Swagger: http://127.0.0.1:8000/docs"
echo "=========================================================="
echo "Press Ctrl+C to stop both servers."
echo ""

# Wait for both processes
wait
