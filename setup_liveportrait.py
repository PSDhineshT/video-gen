#!/usr/bin/env python3
"""
Python setup script to integrate LivePortrait into the project.
This provides a cross-platform alternative to the bash script.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def run_command(cmd, cwd=None, check=True):
    """Run shell command and return output."""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd,
            check=check,
            capture_output=True,
            text=True
        )
        return result.returncode == 0, result.stdout, result.stderr
    except subprocess.CalledProcessError as e:
        return False, e.stdout, e.stderr

def main():
    print("=" * 60)
    print("LivePortrait Integration Setup")
    print("=" * 60)
    
    project_root = Path(__file__).parent
    liveportrait_dir = project_root / "LivePortrait"
    
    # Check if LivePortrait already exists
    if liveportrait_dir.exists():
        print(f"\n✓ LivePortrait directory already exists at: {liveportrait_dir}")
        response = input("Do you want to reinstall? (y/n): ").strip().lower()
        if response != 'y':
            print("Skipping LivePortrait installation")
            return
        
        print("Removing existing LivePortrait directory...")
        import shutil
        shutil.rmtree(liveportrait_dir)
    
    # Step 1: Clone LivePortrait
    print("\nStep 1: Cloning LivePortrait...")
    
    # Try as submodule first
    success, stdout, stderr = run_command(
        "git submodule add https://github.com/KwaiVGI/LivePortrait.git LivePortrait",
        cwd=project_root,
        check=False
    )
    
    if not success:
        # Fall back to regular clone
        print("  (Not a git repo or submodule exists, using regular clone)")
        success, stdout, stderr = run_command(
            "git clone https://github.com/KwaiVGI/LivePortrait.git LivePortrait",
            cwd=project_root
        )
        
        if not success:
            print(f"✗ Failed to clone LivePortrait: {stderr}")
            return
    
    print("✓ LivePortrait cloned successfully")
    
    # Step 2: Install dependencies
    print("\nStep 2: Installing dependencies...")
    
    # Detect platform
    system = platform.system()
    machine = platform.machine()
    
    if system == "Darwin":  # macOS
        print(f"  Detected macOS ({machine})")
        if machine == "arm64":
            print("  Installing for Apple Silicon...")
            requirements_file = "requirements_macOS.txt"
        else:
            print("  Installing for Intel Mac...")
            requirements_file = "requirements.txt"
    else:
        print(f"  Detected {system}")
        requirements_file = "requirements.txt"
    
    # Install LivePortrait requirements
    req_path = liveportrait_dir / requirements_file
    if req_path.exists():
        print(f"  Installing from {requirements_file}...")
        success, stdout, stderr = run_command(
            f"{sys.executable} -m pip install -r {requirements_file}",
            cwd=liveportrait_dir
        )
        
        if success:
            print("✓ Dependencies installed")
        else:
            print(f"⚠ Some dependencies may have failed: {stderr}")
    else:
        print(f"⚠ Requirements file not found: {req_path}")
    
    # Step 3: Download pretrained weights
    print("\nStep 3: Downloading pretrained weights...")
    
    # Install huggingface-cli if needed
    print("  Ensuring huggingface-hub is installed...")
    run_command(f'{sys.executable} -m pip install -U "huggingface_hub[cli]" -q')
    
    # Download weights
    weights_dir = liveportrait_dir / "pretrained_weights"
    
    print("  Downloading from HuggingFace...")
    success, stdout, stderr = run_command(
        f'{sys.executable} -m huggingface_hub.commands.huggingface_cli download '
        f'KwaiVGI/LivePortrait --local-dir pretrained_weights '
        f'--exclude "*.git*" "README.md" "docs"',
        cwd=liveportrait_dir,
        check=False
    )
    
    if not success:
        print("  ⚠ HuggingFace download failed, trying mirror...")
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
        success, stdout, stderr = run_command(
            f'{sys.executable} -m huggingface_hub.commands.huggingface_cli download '
            f'KwaiVGI/LivePortrait --local-dir pretrained_weights '
            f'--exclude "*.git*" "README.md" "docs"',
            cwd=liveportrait_dir,
            check=False
        )
    
    if success or weights_dir.exists():
        print("✓ Pretrained weights downloaded")
    else:
        print("⚠ Failed to download weights automatically")
        print("  Please download manually:")
        print("  huggingface-cli download KwaiVGI/LivePortrait --local-dir LivePortrait/pretrained_weights")
    
    # Step 4: Test installation
    print("\nStep 4: Testing installation...")
    
    test_code = """
import sys
sys.path.insert(0, 'LivePortrait')
try:
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_pipeline import LivePortraitPipeline
    print('✓ LivePortrait successfully integrated!')
except ImportError as e:
    print(f'✗ Import failed: {e}')
    sys.exit(1)
"""
    
    success, stdout, stderr = run_command(
        f'{sys.executable} -c "{test_code}"',
        cwd=project_root,
        check=False
    )
    
    if success:
        print(stdout.strip())
    else:
        print(f"⚠ Import test failed: {stderr}")
        print("  LivePortrait may still work, but there might be missing dependencies")
    
    # Final message
    print("\n" + "=" * 60)
    print("✓ Setup Complete!")
    print("=" * 60)
    print(f"\nLivePortrait is now integrated at: {liveportrait_dir}")
    print("\nTo use it:")
    print("  python generate_video.py \\")
    print("    --image portrait.jpg \\")
    print("    --audio speech.wav \\")
    print("    --output result.mp4 \\")
    print("    --use-liveportrait \\")
    print("    --liveportrait-driving driving.mp4")
    print()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Setup failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
