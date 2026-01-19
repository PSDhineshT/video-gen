#!/usr/bin/env python3
"""
Download required models for video generation
"""

import os
import urllib.request
import zipfile
from pathlib import Path

def download_file(url, destination):
    """Download file with progress bar."""
    print(f"Downloading {url}...")
    
    def progress_hook(block_num, block_size, total_size):
        if total_size > 0:
            percent = min(100, (block_num * block_size * 100) // total_size)
            print(f"\rProgress: {percent}%", end='', flush=True)
    
    urllib.request.urlretrieve(url, destination, progress_hook)
    print(f"\nDownloaded to {destination}")

def extract_zip(zip_path, extract_to):
    """Extract zip file."""
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")

def download_dlib_model():
    """Download dlib face landmark predictor."""
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "shape_predictor_68_face_landmarks.dat"
    
    if model_path.exists():
        print("dlib model already exists")
        return
    
    # Download from dlib's official source
    url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    compressed_path = models_dir / "shape_predictor_68_face_landmarks.dat.bz2"
    
    try:
        download_file(url, compressed_path)
        
        # Extract .bz2 file
        print("Extracting model...")
        import bz2
        with open(compressed_path, 'rb') as f_in:
            with open(model_path, 'wb') as f_out:
                f_out.write(bz2.decompress(f_in.read()))
        
        # Remove compressed file
        compressed_path.unlink()
        print(f"Model extracted to {model_path}")
        
    except Exception as e:
        print(f"Error downloading dlib model: {e}")
        print("You can manually download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")

def main():
    """Main download function."""
    print("Setting up models directory...")
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    # Download dlib model
    download_dlib_model()
    
    print("\nModel setup complete!")
    print("Note: Some models may need to be downloaded manually if automatic download fails.")

if __name__ == "__main__":
    main()
