#!/usr/bin/env python3
"""
LivePortrait Lip Sync Integration Module

This module integrates LivePortrait for accurate audio-driven lip synchronization
while preserving the existing head motion system.

LivePortrait is used ONLY for lip/mouth movements, not for head motion.
"""

import os
import sys
import numpy as np
import cv2
from typing import Tuple, Dict, List, Optional
import torch
from pathlib import Path

class LivePortraitLipSyncer:
    """
    Wrapper for LivePortrait to provide audio-driven lip sync.
    
    This class:
    1. Extracts mouth/lip motion from audio-driven reference
    2. Applies only mouth movements to frames (preserving head motion)
    3. Blends LivePortrait lip sync with existing head motion
    """
    
    def __init__(self, liveportrait_path: str = None, device: str = 'cuda'):
        """
        Initialize LivePortrait lip syncer.
        
        Args:
            liveportrait_path: Path to LivePortrait repository (auto-detected if None)
            device: 'cuda' or 'cpu' or 'mps' (for Apple Silicon)
        """
        self.device = device
        self.liveportrait_available = False
        
        # Auto-detect LivePortrait path
        if liveportrait_path is None:
            # Try multiple locations
            possible_paths = [
                os.path.join(os.path.dirname(__file__), 'LivePortrait'),  # Same directory
                os.path.join(os.getcwd(), 'LivePortrait'),  # Current working directory
                './LivePortrait',  # Relative path
            ]
            
            for path in possible_paths:
                if os.path.exists(path) and os.path.exists(os.path.join(path, 'src')):
                    liveportrait_path = os.path.abspath(path)
                    print(f"✓ Auto-detected LivePortrait at: {liveportrait_path}")
                    break
            
            if liveportrait_path is None:
                liveportrait_path = os.path.join(os.path.dirname(__file__), 'LivePortrait')
        
        self.liveportrait_path = os.path.abspath(liveportrait_path)
        
        # Check if LivePortrait is installed
        if os.path.exists(liveportrait_path):
            sys.path.insert(0, liveportrait_path)
            try:
                from src.config.inference_config import InferenceConfig
                from src.live_portrait_pipeline import LivePortraitPipeline
                
                self.InferenceConfig = InferenceConfig
                self.LivePortraitPipeline = LivePortraitPipeline
                self.liveportrait_available = True
                
                # Initialize pipeline
                self._init_pipeline()
                
                print("✓ LivePortrait loaded successfully")
            except ImportError as e:
                print(f"⚠ LivePortrait not available: {e}")
                print("  Falling back to viseme-based lip sync")
        else:
            print(f"⚠ LivePortrait not found at {liveportrait_path}")
            print("  Falling back to viseme-based lip sync")
    
    def _init_pipeline(self):
        """Initialize LivePortrait pipeline."""
        try:
            # Create inference config
            self.config = self.InferenceConfig()
            
            # Set device
            if self.device == 'mps':
                os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
            
            # Initialize pipeline
            self.pipeline = self.LivePortraitPipeline(
                inference_cfg=self.config,
                device=self.device
            )
            
            print(f"  Device: {self.device}")
            
        except Exception as e:
            print(f"⚠ Failed to initialize LivePortrait pipeline: {e}")
            self.liveportrait_available = False
    
    def is_available(self) -> bool:
        """Check if LivePortrait is available."""
        return self.liveportrait_available
    
    def generate_lip_sync_from_audio(self, source_image: np.ndarray, 
                                     audio_path: str,
                                     fps: int = 30) -> List[np.ndarray]:
        """
        Generate lip-synced frames from audio using LivePortrait.
        
        Strategy:
        1. Create a neutral driving video from audio (using a reference face)
        2. Extract only mouth/lip motion parameters
        3. Apply to source image
        
        Args:
            source_image: Source face image (RGB)
            audio_path: Path to audio file
            fps: Target frames per second
            
        Returns:
            List of lip-synced frames (RGB)
        """
        if not self.liveportrait_available:
            raise RuntimeError("LivePortrait not available")
        
        # This is a simplified approach - in practice, you'd need:
        # 1. A reference talking face video synced to the audio
        # 2. Or use a separate audio-to-motion model (e.g., Wav2Lip, SadTalker)
        #    to generate driving motion
        
        # For now, return empty list (will be implemented with driving video)
        print("⚠ Audio-to-driving-motion not yet implemented")
        print("  Use generate_lip_sync_from_driving() with a driving video")
        return []
    
    def generate_lip_sync_from_driving(self, source_image: np.ndarray,
                                       driving_video_path: str,
                                       extract_mouth_only: bool = True) -> List[np.ndarray]:
        """
        Generate lip-synced frames from a driving video.
        
        Args:
            source_image: Source face image (RGB, H x W x 3)
            driving_video_path: Path to driving video with mouth movements
            extract_mouth_only: If True, extract only mouth region motion
            
        Returns:
            List of lip-synced frames (RGB)
        """
        if not self.liveportrait_available:
            raise RuntimeError("LivePortrait not available")
        
        try:
            # Prepare source image
            source_rgb = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR) if source_image.shape[2] == 3 else source_image
            
            # Run LivePortrait inference
            # Note: This uses the standard LivePortrait API
            result = self.pipeline.execute(
                source=source_rgb,
                driving=driving_video_path,
                flag_lip_zero=False,  # Enable lip motion
                flag_eye_retargeting=False,  # Disable eye motion (we want lip only)
                flag_stitching=True,  # Enable stitching for better quality
            )
            
            # Extract frames
            frames = []
            if result is not None and 'output_video' in result:
                # Convert output video to frames
                video_path = result['output_video']
                cap = cv2.VideoCapture(video_path)
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                
                cap.release()
            
            return frames
            
        except Exception as e:
            print(f"Error in LivePortrait inference: {e}")
            return []
    
    def extract_mouth_motion_params(self, driving_video_path: str) -> Dict[str, np.ndarray]:
        """
        Extract mouth motion parameters from driving video.
        
        This extracts the motion coefficients that control mouth/lip movement,
        which can be applied to different source images.
        
        Args:
            driving_video_path: Path to driving video
            
        Returns:
            Dictionary with mouth motion parameters per frame
        """
        if not self.liveportrait_available:
            raise RuntimeError("LivePortrait not available")
        
        try:
            # Use LivePortrait's motion extraction
            # This extracts the latent motion representation
            motion_params = self.pipeline.extract_motion(driving_video_path)
            
            # Filter to mouth-only parameters
            # LivePortrait uses expression parameters - indices 20-40 typically control mouth
            mouth_params = {
                'expression': motion_params['expression'][:, 20:40],  # Mouth expression coefficients
                'rotation': np.zeros_like(motion_params['rotation']),  # Zero out head rotation
                'translation': np.zeros_like(motion_params['translation']),  # Zero out translation
            }
            
            return mouth_params
            
        except Exception as e:
            print(f"Error extracting mouth motion: {e}")
            return {}
    
    def apply_mouth_motion_to_frame(self, source_image: np.ndarray,
                                    mouth_params: Dict[str, np.ndarray],
                                    frame_idx: int) -> np.ndarray:
        """
        Apply mouth motion parameters to a single frame.
        
        This allows combining LivePortrait lip sync with custom head motion.
        
        Args:
            source_image: Source image with head motion already applied
            mouth_params: Mouth motion parameters from extract_mouth_motion_params()
            frame_idx: Frame index to apply
            
        Returns:
            Frame with lip sync applied (RGB)
        """
        if not self.liveportrait_available:
            raise RuntimeError("LivePortrait not available")
        
        try:
            # Get parameters for this frame
            frame_expression = mouth_params['expression'][frame_idx]
            
            # Apply using LivePortrait's retargeting
            result = self.pipeline.retarget(
                source=source_image,
                expression=frame_expression,
                rotation=mouth_params['rotation'][frame_idx],
                translation=mouth_params['translation'][frame_idx],
            )
            
            return result
            
        except Exception as e:
            print(f"Error applying mouth motion: {e}")
            return source_image


class LivePortraitLipSyncIntegration:
    """
    Integration layer that combines LivePortrait lip sync with existing head motion.
    
    Workflow:
    1. Existing system generates head motion frames
    2. LivePortrait extracts mouth motion from audio/driving video
    3. Mouth motion is applied to head motion frames
    4. Final frames have: custom head motion + LivePortrait lip sync
    """
    
    def __init__(self, liveportrait_path: str = None, device: str = 'cuda'):
        """Initialize integration."""
        self.lipsyncer = LivePortraitLipSyncer(liveportrait_path, device)
    
    def is_available(self) -> bool:
        """Check if LivePortrait is available."""
        return self.lipsyncer.is_available()
    
    def process_frames_with_lipsync(self, 
                                    head_motion_frames: List[np.ndarray],
                                    driving_video_path: str,
                                    blend_mode: str = 'mouth_only') -> List[np.ndarray]:
        """
        Apply LivePortrait lip sync to frames that already have head motion.
        
        Args:
            head_motion_frames: Frames with head motion applied
            driving_video_path: Driving video for lip sync
            blend_mode: 'mouth_only' or 'full' (how to blend)
            
        Returns:
            Frames with both head motion and lip sync
        """
        if not self.lipsyncer.is_available():
            print("⚠ LivePortrait not available, returning original frames")
            return head_motion_frames
        
        # Extract mouth motion from driving video
        print("Extracting mouth motion from driving video...")
        mouth_params = self.lipsyncer.extract_mouth_motion_params(driving_video_path)
        
        if not mouth_params:
            print("⚠ Failed to extract mouth motion")
            return head_motion_frames
        
        # Apply mouth motion to each frame
        print(f"Applying lip sync to {len(head_motion_frames)} frames...")
        result_frames = []
        
        for i, frame in enumerate(head_motion_frames):
            if i < len(mouth_params['expression']):
                # Apply mouth motion while preserving head motion
                synced_frame = self.lipsyncer.apply_mouth_motion_to_frame(
                    frame, mouth_params, i
                )
                result_frames.append(synced_frame)
            else:
                # No more mouth motion data, use original frame
                result_frames.append(frame)
        
        return result_frames
    
    def blend_mouth_region(self, original_frame: np.ndarray, 
                          lipsynced_frame: np.ndarray,
                          mouth_landmarks: np.ndarray) -> np.ndarray:
        """
        Blend only the mouth region from LivePortrait into the original frame.
        
        This preserves head motion while replacing mouth area with LivePortrait output.
        
        Args:
            original_frame: Frame with head motion
            lipsynced_frame: Frame from LivePortrait
            mouth_landmarks: Mouth landmark points (48-68 in 68-point model)
            
        Returns:
            Blended frame
        """
        result = original_frame.copy()
        
        # Create mouth mask from landmarks
        mask = np.zeros(original_frame.shape[:2], dtype=np.float32)
        
        if len(mouth_landmarks) > 0:
            # Get mouth region bounding box with padding
            x_min = int(np.min(mouth_landmarks[:, 0]) - 20)
            x_max = int(np.max(mouth_landmarks[:, 0]) + 20)
            y_min = int(np.min(mouth_landmarks[:, 1]) - 20)
            y_max = int(np.max(mouth_landmarks[:, 1]) + 20)
            
            # Create smooth mask
            mask[y_min:y_max, x_min:x_max] = 1.0
            mask = cv2.GaussianBlur(mask, (51, 51), 15)
            mask = np.stack([mask] * 3, axis=2)
            
            # Blend
            result = (lipsynced_frame * mask + original_frame * (1 - mask)).astype(np.uint8)
        
        return result


def create_driving_video_from_audio(audio_path: str, 
                                    reference_face_path: str,
                                    output_path: str,
                                    method: str = 'wav2lip') -> str:
    """
    Helper function to create a driving video from audio.
    
    This is needed because LivePortrait requires a driving video.
    We can use Wav2Lip or similar to create a reference talking face.
    
    Args:
        audio_path: Input audio file
        reference_face_path: Reference face image/video
        output_path: Output driving video path
        method: 'wav2lip', 'sadtalker', or 'generic'
        
    Returns:
        Path to generated driving video
    """
    print(f"Creating driving video from audio using {method}...")
    
    if method == 'wav2lip':
        # Use Wav2Lip to generate driving video
        # This requires Wav2Lip to be installed
        try:
            from wav2lip_inference import generate_video as wav2lip_generate
            wav2lip_generate(reference_face_path, audio_path, output_path)
            return output_path
        except ImportError:
            print("⚠ Wav2Lip not available")
    
    elif method == 'sadtalker':
        # Use SadTalker to generate driving video
        try:
            from sadtalker_inference import generate_video as sadtalker_generate
            sadtalker_generate(reference_face_path, audio_path, output_path)
            return output_path
        except ImportError:
            print("⚠ SadTalker not available")
    
    # Fallback: return empty string
    print("⚠ No audio-to-video method available")
    print("  Please provide a pre-made driving video")
    return ""


if __name__ == "__main__":
    # Test LivePortrait integration
    print("Testing LivePortrait Lip Sync Integration...")
    
    integration = LivePortraitLipSyncIntegration()
    
    if integration.is_available():
        print("✓ LivePortrait is available and ready")
    else:
        print("✗ LivePortrait is not available")
        print("\nTo install LivePortrait:")
        print("1. git clone https://github.com/KwaiVGI/LivePortrait")
        print("2. cd LivePortrait")
        print("3. conda create -n LivePortrait python=3.10")
        print("4. conda activate LivePortrait")
        print("5. pip install -r requirements.txt")
        print("6. Download pretrained weights from HuggingFace")
