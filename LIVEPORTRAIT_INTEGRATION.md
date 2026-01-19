# LivePortrait Integration Guide

## Overview

This guide explains how to integrate LivePortrait for production-quality lip synchronization while keeping your existing head motion system intact.

**Key Features:**
- ✅ **Existing head motion preserved** - Your custom head motion system remains unchanged
- ✅ **LivePortrait for lip sync only** - Uses state-of-the-art deep learning for mouth movements
- ✅ **Modular design** - Easy to switch between viseme-based and LivePortrait lip sync
- ✅ **Fallback support** - Automatically falls back to viseme-based if LivePortrait unavailable

---

## Architecture

### Pipeline Flow

```
Input: Source Image + Audio
    ↓
┌─────────────────────────────────────────┐
│ Step 1: Head Motion Generation          │
│ (Your existing system - UNCHANGED)      │
│ - Audio feature extraction              │
│ - Kalman filtering                      │
│ - Motion parameter generation           │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ Step 2: Apply Head Motion to Frames     │
│ - Rotation, translation, scaling        │
│ - Generates frames with head motion     │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ Step 3: LivePortrait Lip Sync           │
│ (NEW - Replaces viseme-based lip sync)  │
│ - Extract mouth motion from driving vid │
│ - Apply to head motion frames           │
│ - Blend mouth region only               │
└─────────────────────────────────────────┘
    ↓
Output: Video with Head Motion + Accurate Lip Sync
```

---

## Installation

### Step 1: Install LivePortrait

```bash
# Clone LivePortrait repository
cd /path/to/your/project
git clone https://github.com/KwaiVGI/LivePortrait
cd LivePortrait

# Create conda environment
conda create -n LivePortrait python=3.10
conda activate LivePortrait

# Install PyTorch (choose based on your CUDA version)
# For CUDA 11.8:
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121

# For CPU only:
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0

# For macOS with Apple Silicon:
pip install torch torchvision torchaudio

# Install dependencies
pip install -r requirements.txt

# For macOS with Apple Silicon (alternative):
pip install -r requirements_macOS.txt
```

### Step 2: Download Pretrained Weights

```bash
# Using HuggingFace (recommended)
pip install -U "huggingface_hub[cli]"
huggingface-cli download KwaiVGI/LivePortrait --local-dir pretrained_weights --exclude "*.git*" "README.md" "docs"

# If HuggingFace is blocked, use mirror:
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download KwaiVGI/LivePortrait --local-dir pretrained_weights --exclude "*.git*" "README.md" "docs"
```

### Step 3: Verify Installation

```bash
# Test LivePortrait
python inference.py

# You should see output video: animations/s6--d0_concat.mp4
```

---

## Usage

### Method 1: Command Line (Recommended)

#### Option A: With Pre-made Driving Video

If you have a driving video with good lip movements:

```bash
python generate_video.py \
    --image portrait.jpg \
    --audio speech.wav \
    --output result.mp4 \
    --use-liveportrait \
    --liveportrait-path ./LivePortrait \
    --liveportrait-driving driving_video.mp4 \
    --device cuda
```

**Parameters:**
- `--use-liveportrait`: Enable LivePortrait lip sync
- `--liveportrait-path`: Path to LivePortrait repository (default: ./LivePortrait)
- `--liveportrait-driving`: Driving video with mouth movements
- `--device`: cuda/cpu/mps (Apple Silicon)

#### Option B: Create Driving Video from Audio (Advanced)

If you need to create a driving video from audio first:

```bash
# Step 1: Create driving video using Wav2Lip or SadTalker
# (This requires additional setup - see Advanced section)

# Step 2: Use the driving video
python generate_video.py \
    --image portrait.jpg \
    --audio speech.wav \
    --output result.mp4 \
    --use-liveportrait \
    --liveportrait-driving generated_driving.mp4
```

---

### Method 2: Python API

```python
from generate_video import VideoGenerator

# Initialize with LivePortrait
generator = VideoGenerator(
    use_liveportrait=True,
    liveportrait_path='./LivePortrait',
    liveportrait_driving_video='driving.mp4',
    device='cuda'
)

# Generate video
success = generator.generate_video(
    image_path='portrait.jpg',
    audio_path='speech.wav',
    output_path='result.mp4',
    fps=30
)
```

---

### Method 3: Web Interface

```bash
# Set environment variables
export USE_LIVEPORTRAIT=true
export LIVEPORTRAIT_PATH=./LivePortrait
export DEVICE=cuda

# Start web server
python app.py

# Open http://localhost:5000
```

**Note:** Web interface currently requires pre-made driving videos. Upload both source image and driving video.

---

## How It Works

### 1. Head Motion (Existing System - Unchanged)

Your existing head motion system generates frames with:
- Nodding (vertical rotation)
- Tilting (side-to-side rotation)
- Turning (horizontal shift)
- Stabilization (Kalman filter, low-pass filter)

**This remains completely unchanged.**

### 2. LivePortrait Lip Sync (New)

LivePortrait processes the head motion frames:

```python
# Pseudo-code of the integration
head_motion_frames = []
for frame_idx in range(total_frames):
    # Apply your existing head motion
    frame = apply_head_motion(source_image, motion_params[frame_idx])
    head_motion_frames.append(frame)

# Apply LivePortrait lip sync to all frames
lipsynced_frames = liveportrait.process_frames_with_lipsync(
    head_motion_frames=head_motion_frames,
    driving_video_path='driving.mp4',
    blend_mode='mouth_only'  # Only replace mouth region
)
```

### 3. Mouth Region Blending

LivePortrait output is blended only in the mouth region:

```python
# Extract mouth landmarks (points 48-68)
mouth_mask = create_smooth_mask(mouth_landmarks)

# Blend only mouth region
final_frame = (
    liveportrait_frame * mouth_mask + 
    head_motion_frame * (1 - mouth_mask)
)
```

This preserves your head motion while replacing mouth movements with LivePortrait's accurate lip sync.

---

## Creating Driving Videos

LivePortrait requires a **driving video** with mouth movements. Here are your options:

### Option 1: Use Existing Talking Videos

Use any video of someone talking:
- YouTube videos (download and crop to face)
- Stock footage of talking heads
- Your own recordings

**Requirements:**
- 1:1 aspect ratio (512x512 or 256x256)
- Focus on face/head area
- Minimal shoulder movement
- First frame should be frontal with neutral expression

### Option 2: Generate from Audio (Recommended)

Use Wav2Lip or SadTalker to create a driving video from your audio:

#### Using Wav2Lip

```bash
# Install Wav2Lip
git clone https://github.com/Rudrabha/Wav2Lip
cd Wav2Lip
pip install -r requirements.txt

# Download pretrained model
# (See Wav2Lip README for download links)

# Generate driving video
python inference.py \
    --checkpoint_path checkpoints/wav2lip.pth \
    --face reference_face.jpg \
    --audio speech.wav \
    --outfile driving_video.mp4
```

#### Using SadTalker

```bash
# Install SadTalker
git clone https://github.com/OpenTalker/SadTalker
cd SadTalker
pip install -r requirements.txt

# Generate driving video
python inference.py \
    --driven_audio speech.wav \
    --source_image reference_face.jpg \
    --result_dir ./results
```

### Option 3: Use LivePortrait's Motion Templates

LivePortrait can save motion as `.pkl` files:

```bash
# Generate motion template from video
python inference.py -s source.jpg -d driving.mp4
# This creates driving.pkl

# Reuse motion template
python inference.py -s new_source.jpg -d driving.pkl
```

---

## Performance Comparison

| Method | Lip Sync Quality | Speed | GPU Required |
|--------|-----------------|-------|--------------|
| **Viseme-based** (existing) | Good | Fast (~5 fps) | No |
| **LivePortrait** (new) | Excellent | Medium (~2-3 fps) | Yes (recommended) |
| **Wav2Lip** (alternative) | Excellent | Slow (~1 fps) | Yes |

**Recommendation:** Use LivePortrait for best quality. Falls back to viseme-based if unavailable.

---

## Configuration

### Device Selection

```bash
# NVIDIA GPU (fastest)
--device cuda

# CPU (slowest, ~20x slower)
--device cpu

# Apple Silicon (macOS)
--device mps
```

### Quality vs Speed Trade-offs

**High Quality (Slower):**
```python
generator = VideoGenerator(
    use_liveportrait=True,
    device='cuda'
)
# Temporal smoothing: 0.7 (default)
```

**Faster (Lower Quality):**
```python
# Disable LivePortrait, use viseme-based
generator = VideoGenerator(
    use_liveportrait=False
)
# Temporal smoothing: 0.5 (more responsive)
```

---

## Troubleshooting

### Issue: "LivePortrait not available"

**Solution:**
1. Check LivePortrait installation: `ls ./LivePortrait`
2. Verify pretrained weights: `ls ./LivePortrait/pretrained_weights`
3. Test LivePortrait standalone: `cd LivePortrait && python inference.py`

### Issue: "CUDA out of memory"

**Solutions:**
1. Reduce video resolution: Resize input image to 512x512
2. Use CPU: `--device cpu`
3. Process in batches (modify code to process fewer frames at once)

### Issue: Lip sync doesn't match audio

**Causes:**
- Driving video doesn't match audio content
- Driving video has different speech rate

**Solutions:**
1. Generate driving video from the same audio using Wav2Lip
2. Use a generic talking video with similar speech patterns
3. Adjust driving video speed to match audio

### Issue: Mouth region looks blurry

**Solution:**
Adjust blend mask size in `liveportrait_lipsyncer.py`:

```python
# Increase padding for smoother blend
x_min = int(np.min(mouth_landmarks[:, 0]) - 30)  # Increase from 20 to 30
x_max = int(np.max(mouth_landmarks[:, 0]) + 30)

# Increase blur for smoother transition
mask = cv2.GaussianBlur(mask, (71, 71), 20)  # Increase from (51, 51), 15
```

---

## Advanced: Full Audio-to-Video Pipeline

For a complete audio-driven pipeline without pre-made driving videos:

### Step 1: Install Wav2Lip

```bash
git clone https://github.com/Rudrabha/Wav2Lip
cd Wav2Lip
pip install -r requirements.txt
# Download pretrained models (see Wav2Lip README)
```

### Step 2: Create Helper Script

Create `create_driving_video.py`:

```python
#!/usr/bin/env python3
import subprocess
import os

def create_driving_from_audio(audio_path, reference_face, output_path):
    """Generate driving video using Wav2Lip."""
    cmd = [
        'python', 'Wav2Lip/inference.py',
        '--checkpoint_path', 'Wav2Lip/checkpoints/wav2lip.pth',
        '--face', reference_face,
        '--audio', audio_path,
        '--outfile', output_path
    ]
    subprocess.run(cmd, check=True)
    return output_path

if __name__ == '__main__':
    create_driving_from_audio(
        'speech.wav',
        'reference_face.jpg',
        'driving_video.mp4'
    )
```

### Step 3: Integrated Workflow

```bash
# 1. Create driving video from audio
python create_driving_video.py

# 2. Generate final video with LivePortrait
python generate_video.py \
    --image portrait.jpg \
    --audio speech.wav \
    --output result.mp4 \
    --use-liveportrait \
    --liveportrait-driving driving_video.mp4
```

---

## Code Structure

### Files Modified/Added

1. **`liveportrait_lipsyncer.py`** (NEW)
   - LivePortrait wrapper class
   - Mouth motion extraction
   - Frame blending utilities

2. **`face_animator.py`** (MODIFIED)
   - Added `use_liveportrait` parameter
   - LivePortrait integration initialization
   - Fallback to viseme-based lip sync

3. **`generate_video.py`** (MODIFIED)
   - Added `_generate_frames_with_liveportrait()` method
   - Command-line arguments for LivePortrait
   - Conditional pipeline selection

4. **`app.py`** (MODIFIED)
   - Environment variable support
   - LivePortrait configuration

---

## API Reference

### LivePortraitLipSyncer

```python
from liveportrait_lipsyncer import LivePortraitLipSyncer

# Initialize
syncer = LivePortraitLipSyncer(
    liveportrait_path='./LivePortrait',
    device='cuda'
)

# Check availability
if syncer.is_available():
    # Extract mouth motion
    mouth_params = syncer.extract_mouth_motion_params('driving.mp4')
    
    # Apply to frame
    result = syncer.apply_mouth_motion_to_frame(
        source_image=frame,
        mouth_params=mouth_params,
        frame_idx=0
    )
```

### LivePortraitLipSyncIntegration

```python
from liveportrait_lipsyncer import LivePortraitLipSyncIntegration

# Initialize
integration = LivePortraitLipSyncIntegration(
    liveportrait_path='./LivePortrait',
    device='cuda'
)

# Process frames
result_frames = integration.process_frames_with_lipsync(
    head_motion_frames=frames_with_head_motion,
    driving_video_path='driving.mp4',
    blend_mode='mouth_only'
)
```

---

## Examples

### Example 1: Basic Usage

```bash
python generate_video.py \
    --image examples/portrait.jpg \
    --audio examples/speech.wav \
    --output output.mp4 \
    --use-liveportrait \
    --liveportrait-driving examples/driving.mp4
```

### Example 2: Without LivePortrait (Fallback)

```bash
# Same command, but LivePortrait not installed
# Automatically uses viseme-based lip sync
python generate_video.py \
    --image examples/portrait.jpg \
    --audio examples/speech.wav \
    --output output.mp4
```

### Example 3: Custom Device

```bash
# Use CPU (no GPU required)
python generate_video.py \
    --image portrait.jpg \
    --audio speech.wav \
    --output output.mp4 \
    --use-liveportrait \
    --liveportrait-driving driving.mp4 \
    --device cpu
```

---

## FAQ

**Q: Do I need to modify my existing code?**
A: No. The integration is backward-compatible. Without `--use-liveportrait`, it uses the existing viseme-based system.

**Q: Can I use LivePortrait without a driving video?**
A: Not directly. You need to either provide a driving video or generate one from audio using Wav2Lip/SadTalker.

**Q: Does LivePortrait affect head motion?**
A: No. Head motion is generated first, then LivePortrait only modifies the mouth region.

**Q: What if LivePortrait fails?**
A: The system automatically falls back to viseme-based lip sync.

**Q: Can I use this on CPU?**
A: Yes, but it's ~20x slower than GPU. Use `--device cpu`.

**Q: Does this work on macOS?**
A: Yes, with Apple Silicon use `--device mps`. Intel Macs use `--device cpu`.

---

## Performance Tips

1. **Use GPU**: CUDA is 20x faster than CPU
2. **Resize images**: Use 512x512 or smaller for faster processing
3. **Pre-generate driving videos**: Reuse driving videos for multiple source images
4. **Batch processing**: Process multiple videos in parallel on multi-GPU systems

---

## Summary

**What Changed:**
- ✅ Added LivePortrait integration module
- ✅ Modified face_animator.py to support LivePortrait
- ✅ Updated generate_video.py with new pipeline
- ✅ Added command-line options
- ✅ Maintained backward compatibility

**What Stayed the Same:**
- ✅ Head motion generation (unchanged)
- ✅ Audio processing (unchanged)
- ✅ Viseme-based lip sync (still available as fallback)
- ✅ Web interface (works with both modes)

**Result:**
Production-quality lip sync with LivePortrait while preserving your custom head motion system.
