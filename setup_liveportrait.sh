#!/bin/bash
# Setup script to integrate LivePortrait into the project

set -e  # Exit on error

echo "=========================================="
echo "LivePortrait Integration Setup"
echo "=========================================="

# Check if LivePortrait already exists
if [ -d "LivePortrait" ]; then
    echo "✓ LivePortrait directory already exists"
    read -p "Do you want to reinstall? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Skipping LivePortrait installation"
        exit 0
    fi
    rm -rf LivePortrait
fi

# Clone LivePortrait as submodule
echo ""
echo "Step 1: Cloning LivePortrait..."
git submodule add https://github.com/KwaiVGI/LivePortrait.git LivePortrait 2>/dev/null || \
    git clone https://github.com/KwaiVGI/LivePortrait.git LivePortrait

cd LivePortrait

# Detect OS and setup accordingly
echo ""
echo "Step 2: Installing dependencies..."

if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS
    echo "Detected macOS"
    if [[ $(uname -m) == "arm64" ]]; then
        echo "Installing for Apple Silicon..."
        pip install -r requirements_macOS.txt
    else
        echo "Installing for Intel Mac..."
        pip install -r requirements.txt
    fi
else
    # Linux/Windows
    echo "Detected Linux/Windows"
    pip install -r requirements.txt
fi

# Download pretrained weights
echo ""
echo "Step 3: Downloading pretrained weights..."
pip install -U "huggingface_hub[cli]" -q

if command -v huggingface-cli &> /dev/null; then
    echo "Downloading from HuggingFace..."
    huggingface-cli download KwaiVGI/LivePortrait \
        --local-dir pretrained_weights \
        --exclude "*.git*" "README.md" "docs" || {
        echo "⚠ HuggingFace download failed, trying mirror..."
        export HF_ENDPOINT=https://hf-mirror.com
        huggingface-cli download KwaiVGI/LivePortrait \
            --local-dir pretrained_weights \
            --exclude "*.git*" "README.md" "docs"
    }
else
    echo "⚠ huggingface-cli not found, please download weights manually"
    echo "   Run: huggingface-cli download KwaiVGI/LivePortrait --local-dir LivePortrait/pretrained_weights"
fi

cd ..

# Test installation
echo ""
echo "Step 4: Testing installation..."
python -c "
import sys
sys.path.insert(0, 'LivePortrait')
try:
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_pipeline import LivePortraitPipeline
    print('✓ LivePortrait successfully integrated!')
except ImportError as e:
    print(f'✗ Import failed: {e}')
    sys.exit(1)
"

echo ""
echo "=========================================="
echo "✓ Setup Complete!"
echo "=========================================="
echo ""
echo "LivePortrait is now integrated into your project at: ./LivePortrait"
echo ""
echo "To use it:"
echo "  python generate_video.py --use-liveportrait --liveportrait-driving driving.mp4 ..."
echo ""
