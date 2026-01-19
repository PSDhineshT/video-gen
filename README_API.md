# Programmatic API Usage

## Simple Example

```python
from generate_video import VideoGenerator

# Initialize with LivePortrait
generator = VideoGenerator(
    use_liveportrait=True,
    liveportrait_driving_video='LivePortrait/assets/examples/driving/d0.mp4',
    device='mps'  # 'cuda', 'cpu', or 'mps'
)

# Generate video
generator.generate_video(
    image_path='portrait.jpg',
    audio_path='speech.wav',
    output_path='result.mp4',
    fps=30
)
```

---

## Complete Example

```python
from generate_video import VideoGenerator
import os

def generate_with_liveportrait(image, audio, output, driving_video):
    """Generate video with LivePortrait lip sync."""
    
    # Validate inputs
    if not os.path.exists(image):
        print(f"Error: Image not found: {image}")
        return False
    
    if not os.path.exists(audio):
        print(f"Error: Audio not found: {audio}")
        return False
    
    if not os.path.exists(driving_video):
        print(f"Error: Driving video not found: {driving_video}")
        return False
    
    # Initialize generator
    generator = VideoGenerator(
        use_liveportrait=True,
        liveportrait_path=None,  # Auto-detected from ./LivePortrait
        liveportrait_driving_video=driving_video,
        device='mps'  # or 'cuda' or 'cpu'
    )
    
    # Generate video
    success = generator.generate_video(
        image_path=image,
        audio_path=audio,
        output_path=output,
        fps=30,
        duration=None  # Auto-detect from audio
    )
    
    return success

# Usage
success = generate_with_liveportrait(
    image='examples/portrait.jpg',
    audio='examples/speech.wav',
    output='result.mp4',
    driving_video='LivePortrait/assets/examples/driving/d0.mp4'
)

if success:
    print("✓ Success!")
```

---

## Without LivePortrait (Viseme-based)

```python
from generate_video import VideoGenerator

# Initialize without LivePortrait
generator = VideoGenerator(
    use_liveportrait=False
)

# Generate video with viseme-based lip sync
generator.generate_video(
    image_path='portrait.jpg',
    audio_path='speech.wav',
    output_path='result.mp4',
    fps=30
)
```

---

## Batch Processing

```python
from generate_video import VideoGenerator

# Initialize once
generator = VideoGenerator(
    use_liveportrait=True,
    liveportrait_driving_video='LivePortrait/assets/examples/driving/d0.mp4',
    device='mps'
)

# Process multiple videos
videos = [
    {'image': 'portrait1.jpg', 'audio': 'speech1.wav', 'output': 'video1.mp4'},
    {'image': 'portrait2.jpg', 'audio': 'speech2.wav', 'output': 'video2.mp4'},
    {'image': 'portrait3.jpg', 'audio': 'speech3.wav', 'output': 'video3.mp4'},
]

for i, config in enumerate(videos, 1):
    print(f"Processing video {i}/{len(videos)}...")
    
    success = generator.generate_video(
        image_path=config['image'],
        audio_path=config['audio'],
        output_path=config['output'],
        fps=30
    )
    
    if success:
        print(f"✓ Generated: {config['output']}")
    else:
        print(f"✗ Failed: {config['output']}")
```

---

## API Reference

### VideoGenerator Class

```python
class VideoGenerator:
    def __init__(
        self,
        use_liveportrait: bool = False,
        liveportrait_path: str = None,
        liveportrait_driving_video: str = None,
        device: str = 'cuda'
    ):
        """
        Initialize video generator.
        
        Args:
            use_liveportrait: Enable LivePortrait lip sync
            liveportrait_path: Path to LivePortrait repo (auto-detected if None)
            liveportrait_driving_video: Path to driving video
            device: 'cuda', 'cpu', or 'mps'
        """
```

### generate_video Method

```python
def generate_video(
    self,
    image_path: str,
    audio_path: str,
    output_path: str,
    fps: int = 30,
    duration: float = None
) -> bool:
    """
    Generate video from image and audio.
    
    Args:
        image_path: Path to source portrait image
        audio_path: Path to audio file
        output_path: Path for output video
        fps: Frames per second (default: 30)
        duration: Video duration in seconds (default: auto from audio)
    
    Returns:
        bool: True if successful, False otherwise
    """
```

---

## Parameters

### Device Options

- `'cuda'` - NVIDIA GPU (fastest)
- `'cpu'` - CPU only (slowest)
- `'mps'` - Apple Silicon GPU (macOS)

### FPS Options

- `24` - Cinematic
- `30` - Standard (recommended)
- `60` - High frame rate

### Duration

- `None` - Auto-detect from audio (recommended)
- `10.0` - Specific duration in seconds

---

## Error Handling

```python
from generate_video import VideoGenerator
import os

def safe_generate(image, audio, output, driving_video):
    """Generate video with error handling."""
    
    try:
        # Validate inputs
        if not os.path.exists(image):
            raise FileNotFoundError(f"Image not found: {image}")
        
        if not os.path.exists(audio):
            raise FileNotFoundError(f"Audio not found: {audio}")
        
        if not os.path.exists(driving_video):
            raise FileNotFoundError(f"Driving video not found: {driving_video}")
        
        # Initialize generator
        generator = VideoGenerator(
            use_liveportrait=True,
            liveportrait_driving_video=driving_video,
            device='mps'
        )
        
        # Generate video
        success = generator.generate_video(
            image_path=image,
            audio_path=audio,
            output_path=output,
            fps=30
        )
        
        if not success:
            raise RuntimeError("Video generation failed")
        
        print(f"✓ Success: {output}")
        return True
        
    except FileNotFoundError as e:
        print(f"✗ File error: {e}")
        return False
    
    except RuntimeError as e:
        print(f"✗ Generation error: {e}")
        return False
    
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False

# Usage
safe_generate(
    image='portrait.jpg',
    audio='speech.wav',
    output='result.mp4',
    driving_video='LivePortrait/assets/examples/driving/d0.mp4'
)
```

---

## Running the Examples

### Simple Example
```bash
python simple_example.py
```

### Complete Example
```bash
python generate_with_liveportrait.py
```

### Custom Script
```python
# your_script.py
from generate_video import VideoGenerator

generator = VideoGenerator(
    use_liveportrait=True,
    liveportrait_driving_video='driving.mp4',
    device='mps'
)

generator.generate_video(
    image_path='my_portrait.jpg',
    audio_path='my_audio.wav',
    output_path='my_video.mp4'
)
```

```bash
python your_script.py
```

---

## Summary

**Instead of command line:**
```bash
python generate_video.py --image portrait.jpg --audio speech.wav --output result.mp4 --use-liveportrait --liveportrait-driving driving.mp4
```

**Use Python code:**
```python
from generate_video import VideoGenerator

generator = VideoGenerator(
    use_liveportrait=True,
    liveportrait_driving_video='driving.mp4',
    device='mps'
)

generator.generate_video(
    image_path='portrait.jpg',
    audio_path='speech.wav',
    output_path='result.mp4'
)
```

**Result:** Same output, but programmatically controllable!
