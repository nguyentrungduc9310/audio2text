#!/bin/bash

echo "======================================"
echo " Audio2Text PRO - Setup"
echo "======================================"

# -----------------------------
# Check python
# -----------------------------
echo "Checking Python..."

if ! command -v python3 &> /dev/null
then
    echo "Python3 not found. Please install Python."
    exit
fi

python3 --version


# -----------------------------
# Check ffmpeg
# -----------------------------
echo ""
echo "Checking ffmpeg..."

if ! command -v ffmpeg &> /dev/null
then
    echo "ffmpeg not found."

    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Installing ffmpeg with brew..."
        brew install ffmpeg
    else
        echo "Please install ffmpeg manually."
        exit
    fi
fi

ffmpeg -version | head -n 1


# -----------------------------
# Vietnamese text-to-speech (optional)
# -----------------------------
echo ""
echo "Checking Vietnamese text-to-speech..."

if command -v uv &> /dev/null; then
    if [ ! -x "venv-tts/bin/python" ]; then
        # vieneu needs Python 3.11/3.12 and the main venv is 3.9, so it gets an
        # environment of its own. uv fetches the interpreter if it is missing.
        uv venv --python 3.12 venv-tts \
            && uv pip install --python venv-tts/bin/python -r tts/requirements.txt \
            || echo "TTS setup failed — the app still runs, the read-aloud button will not."
    fi
    if [[ "$OSTYPE" == "darwin"* ]] && ! brew list libsndfile &> /dev/null; then
        # soundfile loads libsndfile at import; without it the worker dies.
        brew install libsndfile
    fi
else
    echo "uv not found — skipping the read-aloud voice."
    echo "  brew install uv && ./setup.sh   to enable it later."
fi


# -----------------------------
# Create venv
# -----------------------------
echo ""
echo "Creating virtual environment..."

python3 -m venv venv


# -----------------------------
# Activate venv
# -----------------------------
echo "Activating virtual environment..."

source venv/bin/activate


# -----------------------------
# Upgrade pip
# -----------------------------
echo ""
echo "Upgrading pip..."

pip install --upgrade pip


# -----------------------------
# Install requirements
# -----------------------------
echo ""
echo "Installing dependencies..."

pip install -r requirements.txt


# -----------------------------
# Report the ASR backend
# -----------------------------
echo ""
echo "Checking ASR backend..."

python -c "
from core.asr_backend import resolve_backend
kind = resolve_backend().kind
if kind == 'mlx':
    print('  MLX (Apple Silicon GPU) — roughly 8x faster than the CPU path')
else:
    print('  CTranslate2 (CPU). Set ASR_BACKEND=ct2 to pin this.')
" || echo "  Could not determine backend"


# -----------------------------
# Create folders
# -----------------------------
echo ""
echo "Creating project folders..."

mkdir -p uploads


# -----------------------------
# Make start script executable
# -----------------------------
chmod +x start.sh


# -----------------------------
# Build the meeting recorder (macOS only)
# -----------------------------
echo ""
echo "Building the meeting recorder..."

if [[ "$OSTYPE" != "darwin"* ]]; then
    echo "  Skipped — meeting capture uses CoreAudio and only runs on macOS."
elif ! command -v swiftc &> /dev/null; then
    echo "  swiftc not found. Install the Xcode command line tools:"
    echo "    xcode-select --install"
    echo "  Everything else works; only in-app meeting recording is unavailable."
else
    mkdir -p desktop/recorder/build
    if swiftc -O desktop/recorder/a2t-record.swift -o desktop/recorder/build/a2t-record 2>/dev/null; then
        echo "  Built desktop/recorder/build/a2t-record"
        echo "  macOS will ask for audio recording permission the first time it runs."
    else
        echo "  Build failed. Meeting recording will be unavailable; the rest still works."
    fi
fi


# -----------------------------
# Check the Claude CLI (optional)
# -----------------------------
echo ""
echo "Checking the Claude CLI (optional, best summaries at no extra cost)..."

if command -v claude &> /dev/null; then
    echo "  Found $(command -v claude) — summaries will run on your Claude plan."
else
    echo "  Not found. Install it to summarise with Claude instead of a local model:"
    echo "    https://claude.com/claude-code"
fi


# -----------------------------
# Check Ollama (optional)
# -----------------------------
echo ""
echo "Checking Ollama (optional, for summarize/translate)..."

if ! command -v ollama &> /dev/null; then
    echo "Ollama not found (optional, for summarize/translate)"
    echo "Install: brew install ollama"
    echo "Then run: ollama pull qwen3.5:4b"
else
    echo "Ollama found!"
    echo "Pulling Qwen 3.5 model (4b)..."
    ollama pull qwen3.5:4b || echo "Could not pull model — you can do this later with: ollama pull qwen3.5:4b"
fi


echo ""
echo "======================================"
echo " Setup complete!"
echo ""
echo "Run the app with:"
echo ""
echo "   ./start.sh"
echo ""
echo "Open browser:"
echo "   http://localhost:8501"
echo "======================================"