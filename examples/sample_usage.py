#!/usr/bin/env python3
"""
Sample usage examples for the video generator
"""

import os
from generate_video import VideoGenerator

def sample_basic_usage():
    """Basic usage example."""
    generator = VideoGenerator()
    
    # Generate video with default settings
    success = generator.generate_video(
        image_path="examples/sample_image.jpg",
        audio_path="examples/sample_audio.wav",
        output_path="examples/output_basic.mp4"
    )
    
    if success:
        print("Basic video generation completed!")
    else:
        print("Basic video generation failed!")

def sample_advanced_usage():
    """Advanced usage with custom settings."""
    generator = VideoGenerator()
    
    # Generate video with custom FPS and duration
    success = generator.generate_video(
        image_path="examples/sample_image.jpg",
        audio_path="examples/sample_audio.wav",
        output_path="examples/output_advanced.mp4",
        fps=60,  # Higher frame rate
        duration=10.0  # Fixed 10 seconds
    )
    
    if success:
        print("Advanced video generation completed!")
    else:
        print("Advanced video generation failed!")

def sample_batch_processing():
    """Batch processing multiple files."""
    generator = VideoGenerator()
    
    # List of input files
    inputs = [
        ("examples/image1.jpg", "examples/audio1.wav", "examples/output1.mp4"),
        ("examples/image2.jpg", "examples/audio2.wav", "examples/output2.mp4"),
        ("examples/image3.jpg", "examples/audio3.wav", "examples/output3.mp4"),
    ]
    
    for i, (image, audio, output) in enumerate(inputs):
        print(f"Processing video {i+1}/{len(inputs)}...")
        
        success = generator.generate_video(image, audio, output)
        
        if success:
            print(f"Video {i+1} completed!")
        else:
            print(f"Video {i+1} failed!")
        
        print("-" * 50)

if __name__ == "__main__":
    print("Video Generator Sample Usage")
    print("=" * 40)
    
    # Check if example files exist
    if not os.path.exists("examples"):
        print("Creating examples directory...")
        os.makedirs("examples", exist_ok=True)
        print("Please add sample image and audio files to the examples directory")
        print("Required files:")
        print("- examples/sample_image.jpg")
        print("- examples/sample_audio.wav")
        print()
    
    # Run examples
    print("1. Basic Usage Example")
    sample_basic_usage()
    print()
    
    print("2. Advanced Usage Example")
    sample_advanced_usage()
    print()
    
    print("3. Batch Processing Example")
    sample_batch_processing()
