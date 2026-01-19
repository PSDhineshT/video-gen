# AI Video Generator with Head Motion

Generate realistic videos from static images and audio inputs with natural head movements and lip-sync.

## Features

- **Head Motion Generation**: Natural head movements based on audio patterns
- **Lip Sync**: Synchronized mouth movements with audio
- **Facial Animation**: Realistic facial expressions
- **Web Interface**: Easy-to-use web UI for input and preview
- **Multiple Output Formats**: Support for various video formats

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download required models:
```bash
python download_models.py
```

## Usage

### Command Line
```bash
python generate_video.py --image input.jpg --audio input.wav --output output.mp4
```

### Web Interface
```bash
python app.py
```
Then open http://localhost:5000 in your browser.

## Project Structure

```
├── generate_video.py      # Main video generation script
├── audio_processor.py     # Audio analysis and processing
├── face_animator.py      # Face animation and head motion
├── app.py                # Flask web interface
├── models/               # Pre-trained models
├── static/               # Static files for web interface
├── templates/            # HTML templates
└── examples/             # Example inputs and outputs
```

## Requirements

- Python 3.8+
- CUDA support (optional, for GPU acceleration)
- 8GB+ RAM recommended

## License

MIT License
# video-gen
