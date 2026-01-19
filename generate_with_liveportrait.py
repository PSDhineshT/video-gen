#!/usr/bin/env python3
"""
Generate video with LivePortrait lip sync - Programmatic API

This script demonstrates how to use LivePortrait integration
programmatically instead of via command line.
"""

from generate_video import VideoGenerator
import os

def generate_video_with_liveportrait(
    image_path: str,
    audio_path: str,
    output_path: str,
    driving_video_path: str,
    fps: int = 30,
    duration: float = None,
    device: str = 'cuda'
):
    """
    Generate video with LivePortrait lip sync.
    
    Args:
        image_path: Path to source portrait image
        audio_path: Path to audio file
        output_path: Path for output video
        driving_video_path: Path to driving video with mouth movements
        fps: Frames per second (default: 30)
        duration: Video duration in seconds (default: auto from audio)
        device: 'cuda', 'cpu', or 'mps' (default: 'cuda')
    
    Returns:
        bool: True if successful, False otherwise
    """
    
    # Validate inputs
    if not os.path.exists(image_path):
        print(f"✗ Error: Image not found: {image_path}")
        return False
    
    if not os.path.exists(audio_path):
        print(f"✗ Error: Audio not found: {audio_path}")
        return False
    
    if not os.path.exists(driving_video_path):
        print(f"✗ Error: Driving video not found: {driving_video_path}")
        return False
    
    print("=" * 60)
    print("Generating Video with LivePortrait Lip Sync")
    print("=" * 60)
    print(f"Image: {image_path}")
    print(f"Audio: {audio_path}")
    print(f"Driving video: {driving_video_path}")
    print(f"Output: {output_path}")
    print(f"Device: {device}")
    print("=" * 60)
    
    # Initialize VideoGenerator with LivePortrait
    generator = VideoGenerator(
        use_liveportrait=True,
        liveportrait_path=None,  # Auto-detected from ./LivePortrait
        liveportrait_driving_video=driving_video_path,
        device=device
    )
    
    # Generate video
    success = generator.generate_video(
        image_path=image_path,
        audio_path=audio_path,
        output_path=output_path,
        fps=fps,
        duration=duration
    )
    
    if success:
        print("\n" + "=" * 60)
        print("✓ Video generated successfully!")
        print(f"✓ Output saved to: {output_path}")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("✗ Video generation failed")
        print("=" * 60)
    
    return success


def generate_video_without_liveportrait(
    image_path: str,
    audio_path: str,
    output_path: str,
    fps: int = 30,
    duration: float = None
):
    """
    Generate video with viseme-based lip sync (fallback mode).
    
    Args:
        image_path: Path to source portrait image
        audio_path: Path to audio file
        output_path: Path for output video
        fps: Frames per second (default: 30)
        duration: Video duration in seconds (default: auto from audio)
    
    Returns:
        bool: True if successful, False otherwise
    """
    
    print("=" * 60)
    print("Generating Video with Viseme-based Lip Sync")
    print("=" * 60)
    print(f"Image: {image_path}")
    print(f"Audio: {audio_path}")
    print(f"Output: {output_path}")
    print("=" * 60)
    
    # Initialize VideoGenerator without LivePortrait
    generator = VideoGenerator(
        use_liveportrait=False
    )
    
    # Generate video
    success = generator.generate_video(
        image_path=image_path,
        audio_path=audio_path,
        output_path=output_path,
        fps=fps,
        duration=duration
    )
    
    if success:
        print("\n" + "=" * 60)
        print("✓ Video generated successfully!")
        print(f"✓ Output saved to: {output_path}")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("✗ Video generation failed")
        print("=" * 60)
    
    return success


# Example usage
if __name__ == '__main__':
    # Example 1: Generate with LivePortrait
    print("\n### Example 1: With LivePortrait ###\n")
    
    success = generate_video_with_liveportrait(
        image_path='examples/portrait.jpg',
        audio_path='examples/speech.wav',
        output_path='output_liveportrait.mp4',
        driving_video_path='LivePortrait/assets/examples/driving/d0.mp4',
        fps=30,
        device='mps'  # Use 'cuda' for NVIDIA GPU, 'cpu' for CPU, 'mps' for Apple Silicon
    )
    
    # Example 2: Generate without LivePortrait (fallback)
    print("\n\n### Example 2: Without LivePortrait (Viseme-based) ###\n")
    
    success = generate_video_without_liveportrait(
        image_path='examples/portrait.jpg',
        audio_path='examples/speech.wav',
        output_path='output_viseme.mp4',
        fps=30
    )
    
    # Example 3: Batch processing with LivePortrait
    print("\n\n### Example 3: Batch Processing ###\n")
    
    batch_configs = [
        {
            'image': 'examples/portrait1.jpg',
            'audio': 'examples/speech1.wav',
            'output': 'batch_output1.mp4',
            'driving': 'LivePortrait/assets/examples/driving/d0.mp4'
        },
        {
            'image': 'examples/portrait2.jpg',
            'audio': 'examples/speech2.wav',
            'output': 'batch_output2.mp4',
            'driving': 'LivePortrait/assets/examples/driving/d0.mp4'
        },
    ]
    
    for i, config in enumerate(batch_configs, 1):
        print(f"\n--- Processing video {i}/{len(batch_configs)} ---\n")
        
        # Check if files exist
        if not os.path.exists(config['image']):
            print(f"⚠ Skipping: Image not found - {config['image']}")
            continue
        if not os.path.exists(config['audio']):
            print(f"⚠ Skipping: Audio not found - {config['audio']}")
            continue
        
        generate_video_with_liveportrait(
            image_path=config['image'],
            audio_path=config['audio'],
            output_path=config['output'],
            driving_video_path=config['driving'],
            device='mps'
        )
