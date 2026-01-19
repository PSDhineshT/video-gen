# Installing LivePortrait Directly in Your Project

## Quick Install (Recommended)

### Option 1: Automated Setup (Python)

```bash
# Run the setup script
python setup_liveportrait.py
```

This will:
1. Clone LivePortrait into `./LivePortrait`
2. Install all dependencies
3. Download pretrained weights
4. Test the installation

### Option 2: Automated Setup (Bash - Linux/macOS)

```bash
# Make script executable and run
chmod +x setup_liveportrait.sh
./setup_liveportrait.sh
```

---

## Manual Installation

If you prefer to install manually:

### Step 1: Clone LivePortrait

```bash
# As a git submodule (if your project is a git repo)
git submodule add https://github.com/KwaiVGI/LivePortrait.git LivePortrait

# OR as a regular clone
git clone https://github.com/KwaiVGI/LivePortrait.git LivePortrait
```

### Step 2: Install Dependencies

```bash
cd LivePortrait

# For Linux/Windows with CUDA 11.8
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# For Linux/Windows with CUDA 12.1
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# For macOS with Apple Silicon
pip install torch torchvision torchaudio
pip install -r requirements_macOS.txt

# For CPU only
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0
pip install -r requirements.txt
```

### Step 3: Download Pretrained Weights

```bash
# Install HuggingFace CLI
pip install -U "huggingface_hub[cli]"

# Download weights
huggingface-cli download KwaiVGI/LivePortrait \
    --local-dir pretrained_weights \
    --exclude "*.git*" "README.md" "docs"

# If HuggingFace is blocked, use mirror:
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download KwaiVGI/LivePortrait \
    --local-dir pretrained_weights \
    --exclude "*.git*" "README.md" "docs"
```

### Step 4: Return to Project Root

```bash
cd ..
```

---

## Verify Installation

```bash
# Test that LivePortrait is accessible
python -c "
import sys
sys.path.insert(0, 'LivePortrait')
from src.config.inference_config import InferenceConfig
from src.live_portrait_pipeline import LivePortraitPipeline
print('✓ LivePortrait successfully integrated!')
"
```

---

## Project Structure

After installation, your project should look like:

```
windsurf-project/
├── LivePortrait/              # ← Integrated LivePortrait
│   ├── src/
│   ├── pretrained_weights/
│   ├── requirements.txt
│   └── ...
├── liveportrait_lipsyncer.py  # Your integration module
├── face_animator.py
├── generate_video.py
├── audio_processor.py
├── app.py
├── setup_liveportrait.py      # Setup script
├── requirements.txt           # Your project dependencies
└── requirements_liveportrait.txt  # LivePortrait dependencies
```

---

## Usage After Installation

### Command Line

```bash
# LivePortrait will be auto-detected in ./LivePortrait
python generate_video.py \
    --image portrait.jpg \
    --audio speech.wav \
    --output result.mp4 \
    --use-liveportrait \
    --liveportrait-driving driving.mp4
```

### Python API

```python
from generate_video import VideoGenerator

# No need to specify liveportrait_path - auto-detected!
generator = VideoGenerator(
    use_liveportrait=True,
    liveportrait_driving_video='driving.mp4',
    device='cuda'
)

generator.generate_video(
    image_path='portrait.jpg',
    audio_path='speech.wav',
    output_path='result.mp4'
)
```

---

## Auto-Detection

The integration automatically detects LivePortrait in these locations:

1. `./LivePortrait` (project root)
2. Same directory as `liveportrait_lipsyncer.py`
3. Current working directory

You don't need to specify `--liveportrait-path` if LivePortrait is in any of these locations.

---

## Updating LivePortrait

### If installed as submodule:

```bash
git submodule update --remote LivePortrait
```

### If installed as regular clone:

```bash
cd LivePortrait
git pull origin main
cd ..
```

---

## Uninstalling

```bash
# Remove LivePortrait directory
rm -rf LivePortrait

# If installed as submodule, also remove from git:
git submodule deinit -f LivePortrait
git rm -f LivePortrait
rm -rf .git/modules/LivePortrait
```

---

## Troubleshooting

### "LivePortrait not found"

**Solution:**
```bash
# Check if directory exists
ls -la LivePortrait

# If not, run setup script
python setup_liveportrait.py
```

### "Import error: No module named 'src'"

**Solution:**
```bash
# Verify LivePortrait structure
ls LivePortrait/src

# If src/ is missing, re-clone
rm -rf LivePortrait
python setup_liveportrait.py
```

### "Pretrained weights not found"

**Solution:**
```bash
cd LivePortrait
huggingface-cli download KwaiVGI/LivePortrait \
    --local-dir pretrained_weights \
    --exclude "*.git*" "README.md" "docs"
cd ..
```

### "CUDA out of memory"

**Solutions:**
1. Use CPU: `--device cpu`
2. Reduce image size to 512x512
3. Close other GPU applications

---

## Platform-Specific Notes

### macOS (Apple Silicon)

```bash
# Use MPS device for GPU acceleration
python generate_video.py ... --device mps

# Install with macOS requirements
cd LivePortrait
pip install -r requirements_macOS.txt
```

### Windows

```bash
# Use PowerShell or Command Prompt
python setup_liveportrait.py

# If git submodule fails, use regular clone
git clone https://github.com/KwaiVGI/LivePortrait.git LivePortrait
```

### Linux

```bash
# Standard installation works
./setup_liveportrait.sh

# Or use Python script
python setup_liveportrait.py
```

---

## Benefits of Integrated Installation

✅ **Single project** - Everything in one place
✅ **Auto-detection** - No need to specify paths
✅ **Version control** - Can track LivePortrait version with submodule
✅ **Easy deployment** - Clone once, everything included
✅ **No external dependencies** - Self-contained project

---

## Comparison: Integrated vs Separate

| Aspect | Integrated (This Method) | Separate Installation |
|--------|-------------------------|----------------------|
| Location | `./LivePortrait` | Anywhere on system |
| Path specification | Auto-detected | Must specify `--liveportrait-path` |
| Updates | `git submodule update` | Manual |
| Deployment | Clone once | Clone + setup separately |
| Disk space | One copy per project | One copy shared |

---

## Next Steps

1. ✅ Install LivePortrait using setup script
2. ✅ Verify installation
3. ✅ Test with sample data
4. ✅ Generate your first video!

```bash
# Quick test
python generate_video.py \
    --image examples/portrait.jpg \
    --audio examples/speech.wav \
    --output test_output.mp4 \
    --use-liveportrait \
    --liveportrait-driving LivePortrait/assets/examples/driving/d0.mp4
```

---

## Summary

**Installation:**
```bash
python setup_liveportrait.py
```

**Usage:**
```bash
python generate_video.py \
    --image portrait.jpg \
    --audio speech.wav \
    --output result.mp4 \
    --use-liveportrait \
    --liveportrait-driving driving.mp4
```

**Result:** LivePortrait fully integrated into your project with automatic detection!
