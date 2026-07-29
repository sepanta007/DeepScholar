#!/bin/bash
# Setup development environment for DeepScholar

set -e  # Exit on error

echo "🚀 Setting up DeepScholar development environment..."

# Install macOS system dependencies for WeasyPrint
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "📦 Installing macOS dependencies for WeasyPrint..."
    if ! command -v brew &> /dev/null; then
        echo "⚠️  Homebrew not found. Please install it from https://brew.sh"
        exit 1
    fi
    brew install pango libffi 2>/dev/null || echo "✓ Dependencies already installed"
fi

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating data directories..."
mkdir -p data/{papers,chroma_db,reports,logs}

echo ""
echo "✅ Setup complete!"
echo ""
echo "📝 Next steps:"
echo "   1. Activate venv: source venv/bin/activate"
echo "   2. Fill in your keys: cp .env.example .env  (then edit .env)"
echo "   3. Launch the UI: ./scripts/start_ui.sh"
echo ""
echo "📖 Documentation: see README.md"
