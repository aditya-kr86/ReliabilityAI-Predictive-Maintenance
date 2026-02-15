#!/bin/bash
# Quick Start Script for Predictive Maintenance System

echo "🔧 Starting Predictive Maintenance System..."
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
source .venv/bin/activate

# Check if dependencies are installed
if ! python -c "import fastapi" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Check if models exist
if [ ! -d "models/latest" ]; then
    echo "⚠️  Models not found. Training models (this may take 3-5 minutes)..."
    python -m src.train
    echo "✅ Models trained successfully!"
    echo ""
fi

# Start server
echo "🚀 Starting server..."
echo ""
echo "📱 Open your browser to: http://localhost:8000"
echo "📚 API Documentation: http://localhost:8000/docs"
echo "💚 Health Check: http://localhost:8000/health"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python -m api.main
