#!/bin/bash

# Defusion RAG Server Startup Script
# This script starts the FastAPI server with OpenAI integration

echo "🚀 Starting Defusion RAG Server with OpenAI GPT-4o-mini..."
echo ""

# Set OpenMP workaround for macOS (prevents crash due to duplicate library)
export KMP_DUPLICATE_LIB_OK=TRUE

# Start the server
python3 api.py
