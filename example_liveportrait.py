#!/usr/bin/env python3
"""
Example: Using LivePortrait for Lip Sync

This script demonstrates how to use LivePortrait integration
for accurate lip synchronization while preserving head motion.
"""

import os
from generate_video import VideoGenerator

def example_basic():
    """Basic example with LivePortrait."""
    print("=" * 60)
    print("Example 1: Basic LivePortrait Lip Sync")
    print("=" * 60)
    
    # Initialize generator with LivePortrait
    generator = VideoGenerator(
        use_liveportrait=True,
        liveportrait_path='./LivePortrait',
        liveportrait_driving_video='./LivePortrait/assets/examples/driving/d0.mp4',
        device='cuda'  # Use 'cpu' if no GPU, 'mps' for Apple Silicon
    )
    
    # Generate video
    success = generator.generate_video(
        image_path='examples/portrait.jpg',
        audio_path='examples/speech.wav',
        output_path='output_liveportrait.mp4',
        fps=30
    )
    
    if success:
        print("\n✓ Video generated: output_liveportrait.mp4")
    else:
        print("\n✗ Video generation failed")


def example_fallback():
    """Example with automatic fallback to viseme-based."""
    print("\n" + "=" * 60)
    print("Example 2: Automatic Fallback (No LivePortrait)")
    print("=" * 60)
    
    # Initialize without LivePortrait
    generator = VideoGenerator(
        use_liveportrait=False  # Will use viseme-based lip sync
    )
    
    # Generate video
    success = generator.generate_video(
        image_path='examples/portrait.jpg',
        audio_path='examples/speech.wav',
        output_path='output_viseme.mp4',
        fps=30
    )
    
    if success:
        print("\n✓ Video generated with viseme-based lip sync: output_viseme.mp4")
    else:
        print("\n✗ Video generation failed")


def example_comparison():
    """Generate both versions for comparison."""
    print("\n" + "=" * 60)
    print("Example 3: Side-by-Side Comparison")
    print("=" * 60)
    
    # Check if LivePortrait is available
    liveportrait_available = os.path.exists('./LivePortrait')
    
    if liveportrait_available:
        print("\n1. Generating with LivePortrait...")
        generator_lp = VideoGenerator(
            use_liveportrait=True,
            liveportrait_path='./LivePortrait',
            liveportrait_driving_video='./LivePortrait/assets/examples/driving/d0.mp4',
            device='cuda'
        )
        
        generator_lp.generate_video(
            image_path='examples/portrait.jpg',
            audio_path='examples/speech.wav',
            output_path='comparison_liveportrait.mp4',
            fps=30
        )
        print("   ✓ LivePortrait version saved")
    else:
        print("\n⚠ LivePortrait not found, skipping LivePortrait version")
    
    print("\n2. Generating with viseme-based...")
    generator_viseme = VideoGenerator(use_liveportrait=False)
    
    generator_viseme.generate_video(
        image_path='examples/portrait.jpg',
        audio_path='examples/speech.wav',
        output_path='comparison_viseme.mp4',
        fps=30
    )
    print("   ✓ Viseme-based version saved")
    
    print("\n" + "=" * 60)
    print("Comparison complete!")
    if liveportrait_available:
        print("Compare: comparison_liveportrait.mp4 vs comparison_viseme.mp4")
    else:
        print("Only viseme-based version generated (LivePortrait not installed)")
    print("=" * 60)


def example_custom_driving():
    """Example with custom driving video."""
    print("\n" + "=" * 60)
    print("Example 4: Custom Driving Video")
    print("=" * 60)
    
    # Use your own driving video
    custom_driving = 'path/to/your/driving_video.mp4'
    
    if not os.path.exists(custom_driving):
        print(f"\n⚠ Driving video not found: {custom_driving}")
        print("  Using default driving video instead")
        custom_driving = './LivePortrait/assets/examples/driving/d0.mp4'
    
    generator = VideoGenerator(
        use_liveportrait=True,
        liveportrait_path='./LivePortrait',
        liveportrait_driving_video=custom_driving,
        device='cuda'
    )
    
    success = generator.generate_video(
        image_path='examples/portrait.jpg',
        audio_path='examples/speech.wav',
        output_path='output_custom_driving.mp4',
        fps=30
    )
    
    if success:
        print(f"\n✓ Video generated with custom driving: output_custom_driving.mp4")


def example_batch_processing():
    """Example: Process multiple videos."""
    print("\n" + "=" * 60)
    print("Example 5: Batch Processing")
    print("=" * 60)
    
    # List of inputs
    inputs = [
        {
            'image': 'examples/portrait1.jpg',
            'audio': 'examples/speech1.wav',
            'output': 'batch_output1.mp4'
        },
        {
            'image': 'examples/portrait2.jpg',
            'audio': 'examples/speech2.wav',
            'output': 'batch_output2.mp4'
        },
    ]
    
    # Initialize generator once
    generator = VideoGenerator(
        use_liveportrait=True,
        liveportrait_path='./LivePortrait',
        liveportrait_driving_video='./LivePortrait/assets/examples/driving/d0.mp4',
        device='cuda'
    )
    
    # Process all inputs
    for i, config in enumerate(inputs, 1):
        print(f"\nProcessing video {i}/{len(inputs)}...")
        
        # Check if files exist
        if not os.path.exists(config['image']):
            print(f"  ⚠ Image not found: {config['image']}, skipping")
            continue
        if not os.path.exists(config['audio']):
            print(f"  ⚠ Audio not found: {config['audio']}, skipping")
            continue
        
        success = generator.generate_video(
            image_path=config['image'],
            audio_path=config['audio'],
            output_path=config['output'],
            fps=30
        )
        
        if success:
            print(f"  ✓ Generated: {config['output']}")
        else:
            print(f"  ✗ Failed: {config['output']}")
    
    print("\n" + "=" * 60)
    print("Batch processing complete!")
    print("=" * 60)


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("LivePortrait Integration Examples")
    print("=" * 60)
    
    # Check prerequisites
    print("\nChecking prerequisites...")
    
    if not os.path.exists('./LivePortrait'):
        print("⚠ LivePortrait not found at ./LivePortrait")
        print("  Install with: git clone https://github.com/KwaiVGI/LivePortrait")
        print("  Examples will use fallback mode (viseme-based lip sync)")
    else:
        print("✓ LivePortrait found")
    
    if not os.path.exists('examples'):
        print("\n⚠ Examples directory not found")
        print("  Creating example placeholders...")
        os.makedirs('examples', exist_ok=True)
        print("  Please add portrait.jpg and speech.wav to examples/")
        return
    
    # Run examples
    try:
        # Example 1: Basic usage
        example_basic()
        
        # Example 2: Fallback mode
        example_fallback()
        
        # Example 3: Comparison
        example_comparison()
        
        # Example 4: Custom driving video
        # example_custom_driving()  # Uncomment to run
        
        # Example 5: Batch processing
        # example_batch_processing()  # Uncomment to run
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()
