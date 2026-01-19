#!/usr/bin/env python3
"""
Simple example: Generate video with LivePortrait using code

This is the simplest way to use LivePortrait programmatically.
"""

from generate_video import VideoGenerator

# Initialize generator with LivePortrait
generator = VideoGenerator(
    use_liveportrait=True,
    liveportrait_driving_video='LivePortrait/assets/examples/driving/d0.mp4',
    device='mps'  # Use 'cuda' for NVIDIA GPU, 'cpu' for CPU, 'mps' for Apple Silicon
)

# Generate video
success = generator.generate_video(
    image_path='examples/portrait.jpg',
    audio_path='examples/speech.wav',
    output_path='result.mp4',
    fps=30
)

if success:
    print("✓ Video generated successfully!")
    print("✓ Output: result.mp4")
else:
    print("✗ Video generation failed")
