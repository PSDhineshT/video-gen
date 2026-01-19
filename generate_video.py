#!/usr/bin/env python3
"""
Video Generator with Head Motion
Generates realistic videos from static images and audio with natural head movements.
"""

import cv2
import numpy as np
import os
import argparse
from typing import Tuple, List
import time
from tqdm import tqdm

from audio_processor import AudioProcessor
from face_animator import FaceAnimator
try:
    from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips
except ImportError:
    from moviepy import VideoFileClip, AudioFileClip, concatenate_videoclips
from PIL import Image

class VideoGenerator:
    def __init__(self, use_liveportrait: bool = False, liveportrait_path: str = None, 
                 liveportrait_driving_video: str = None, device: str = 'cuda'):
        self.audio_processor = AudioProcessor()
        self.face_animator = FaceAnimator(
            use_liveportrait=use_liveportrait,
            liveportrait_path=liveportrait_path,
            device=device
        )
        self.use_liveportrait = use_liveportrait
        self.liveportrait_driving_video = liveportrait_driving_video
    
    def generate_video(self, image_path: str, audio_path: str, output_path: str, 
                      fps: int = 30, duration: float = None) -> bool:
        """
        Generate video from image and audio with head motion.
        
        Args:
            image_path: Path to input image
            audio_path: Path to input audio file
            output_path: Path to output video
            fps: Frames per second
            duration: Optional duration in seconds (if None, uses audio duration)
        
        Returns:
            bool: Success status
        """
        try:
            print("Loading and processing inputs...")
            
            # Load image
            image = self._load_image(image_path)
            if image is None:
                print(f"Error: Could not load image from {image_path}")
                return False
            
            # Load and process audio
            audio, audio_sr = self.audio_processor.load_audio(audio_path)
            audio_duration = len(audio) / audio_sr
            
            # Use provided duration or audio duration
            video_duration = duration if duration else audio_duration
            print(f"Video duration: {video_duration:.2f}s")
            
            # Extract audio features
            print("Extracting audio features...")
            features = self.audio_processor.extract_features(audio)
            
            # Extract visemes for lip sync
            print("Extracting visemes for lip sync...")
            viseme_labels = self.audio_processor.extract_visemes(audio)
            
            # Align features to video timeline
            aligned_features = self.audio_processor.align_features_to_video(
                features, video_duration, fps
            )
            
            # Generate mouth animation parameters from visemes
            mouth_animation = self.audio_processor.get_mouth_animation_params(
                viseme_labels, features['energy']
            )
            
            # Align mouth animation to video timeline
            aligned_mouth = {}
            for key, values in mouth_animation.items():
                target_length = int(video_duration * fps)
                aligned_mouth[key] = np.interp(
                    np.linspace(0, len(values)-1, target_length),
                    np.arange(len(values)),
                    values
                )
            
            # Generate head motion parameters
            motion_params = self.audio_processor.get_head_motion_params(
                aligned_features, fps
            )
            
            # Generate video frames
            print("Generating video frames...")
            if self.use_liveportrait and self.liveportrait_driving_video:
                # Use LivePortrait for lip sync
                frames = self._generate_frames_with_liveportrait(
                    image, motion_params, aligned_features, video_duration, fps
                )
            else:
                # Use viseme-based lip sync
                frames = self._generate_frames(
                    image, motion_params, aligned_features, aligned_mouth, video_duration, fps
                )
            
            # Create video with audio
            print("Creating final video...")
            success = self._create_video_with_audio(
                frames, audio_path, output_path, fps
            )
            
            if success:
                print(f"Video successfully saved to: {output_path}")
                return True
            else:
                print("Error: Failed to create video")
                return False
                
        except Exception as e:
            print(f"Error during video generation: {e}")
            return False
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess image."""
        if not os.path.exists(image_path):
            return None
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        # Convert to RGB (for consistency)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Ensure image is not too large (for performance)
        h, w = image.shape[:2]
        max_size = 1024
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        return image
    
    def _generate_frames(self, image: np.ndarray, motion_params: dict, 
                         audio_features: dict, mouth_animation: dict, 
                         duration: float, fps: int) -> List[np.ndarray]:
        """Generate video frames with head motion and lip sync."""
        total_frames = int(duration * fps)
        frames = []
        
        # Detect face and get landmarks
        has_face, face_rect = self.face_animator.detect_face(image)
        if not has_face:
            print("Warning: No face detected, using full image")
            # Create simple animation without face tracking
            for i in tqdm(range(total_frames), desc="Generating frames"):
                frame = self._create_simple_frame(image, i, total_frames, motion_params)
                frames.append(frame)
            return frames
        
        landmarks = self.face_animator.get_landmarks(image, face_rect)
        
        print(f"Generating {total_frames} frames...")
        for i in tqdm(range(total_frames), desc="Generating frames"):
            # Get motion parameters for current frame
            frame_motion = self._get_frame_motion(motion_params, i, total_frames)
            
            # Get mouth animation parameters for lip sync
            frame_mouth_params = self._get_frame_mouth_params(mouth_animation, i, total_frames)
            
            # Apply head motion
            motion_frame, motion_landmarks = self.face_animator.apply_head_motion(
                image, landmarks, frame_motion
            )
            
            # Apply lip sync with viseme-based mouth animation
            final_frame = self.face_animator.generate_lip_sync(
                motion_frame, motion_landmarks, frame_mouth_params
            )
            
            frames.append(final_frame)
        
        # Apply temporal smoothing with reduced factor for better stability
        frames = self.face_animator.smooth_transitions(frames, smoothing_factor=0.7)
        
        return frames
    
    def _generate_frames_with_liveportrait(self, image: np.ndarray, motion_params: dict,
                                           audio_features: dict, duration: float, fps: int) -> List[np.ndarray]:
        """Generate video frames with head motion + LivePortrait lip sync."""
        total_frames = int(duration * fps)
        frames = []
        
        # Detect face and get landmarks
        has_face, face_rect = self.face_animator.detect_face(image)
        if not has_face:
            print("Warning: No face detected, using simple animation")
            for i in tqdm(range(total_frames), desc="Generating frames"):
                frame = self._create_simple_frame(image, i, total_frames, motion_params)
                frames.append(frame)
            return frames
        
        landmarks = self.face_animator.get_landmarks(image, face_rect)
        
        # Step 1: Generate frames with head motion only (no lip sync yet)
        print(f"Generating {total_frames} frames with head motion...")
        head_motion_frames = []
        
        for i in tqdm(range(total_frames), desc="Applying head motion"):
            # Get motion parameters for current frame
            frame_motion = self._get_frame_motion(motion_params, i, total_frames)
            
            # Apply head motion
            motion_frame, motion_landmarks = self.face_animator.apply_head_motion(
                image, landmarks, frame_motion
            )
            
            head_motion_frames.append(motion_frame)
        
        # Step 2: Apply LivePortrait lip sync to head motion frames
        print("Applying LivePortrait lip sync...")
        if self.face_animator.liveportrait_integration:
            frames = self.face_animator.liveportrait_integration.process_frames_with_lipsync(
                head_motion_frames=head_motion_frames,
                driving_video_path=self.liveportrait_driving_video,
                blend_mode='mouth_only'
            )
        else:
            print("⚠ LivePortrait not available, using head motion frames only")
            frames = head_motion_frames
        
        # Step 3: Apply temporal smoothing
        frames = self.face_animator.smooth_transitions(frames, smoothing_factor=0.7)
        
        return frames
    
    def _get_frame_motion(self, motion_params: dict, frame_idx: int, total_frames: int) -> dict:
        """Get motion parameters for specific frame."""
        frame_motion = {}
        
        for param_name, param_values in motion_params.items():
            if frame_idx < len(param_values):
                frame_motion[param_name] = param_values[frame_idx]
            else:
                frame_motion[param_name] = 0.0
        
        return frame_motion
    
    def _get_frame_mouth_params(self, mouth_animation: dict, frame_idx: int, total_frames: int) -> dict:
        """Get mouth animation parameters for lip sync at specific frame."""
        frame_params = {}
        
        for param_name, param_values in mouth_animation.items():
            if frame_idx < len(param_values):
                frame_params[param_name] = param_values[frame_idx]
            else:
                frame_params[param_name] = 0.0
        
        return frame_params
    
    def _create_simple_frame(self, image: np.ndarray, frame_idx: int, 
                            total_frames: int, motion_params: dict) -> np.ndarray:
        """Create simple animation without face tracking."""
        # Simple zoom and pan effect
        h, w = image.shape[:2]
        
        # Calculate zoom factor (subtle zoom in and out)
        zoom_cycle = np.sin(2 * np.pi * frame_idx / total_frames) * 0.05 + 1.0
        
        # Calculate pan offset
        pan_x = np.sin(2 * np.pi * frame_idx / total_frames * 0.5) * w * 0.02
        pan_y = np.cos(2 * np.pi * frame_idx / total_frames * 0.3) * h * 0.02
        
        # Apply transformation
        M = np.float32([
            [zoom_cycle, 0, pan_x],
            [0, zoom_cycle, pan_y]
        ])
        
        frame = cv2.warpAffine(image, M, (w, h))
        return frame
    
    def _create_video_with_audio(self, frames: List[np.ndarray], audio_path: str, 
                                output_path: str, fps: int) -> bool:
        """Create video file with audio track."""
        try:
            # Create temporary video file without audio
            temp_video_path = output_path.replace('.mp4', '_temp.mp4')
            
            # Get frame dimensions
            h, w = frames[0].shape[:2]
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_video_path, fourcc, fps, (w, h))
            
            # Write frames
            for frame in frames:
                # Convert RGB back to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                out.write(frame_bgr)
            
            out.release()
            
            # Add audio using moviepy
            video_clip = VideoFileClip(temp_video_path)
            audio_clip = AudioFileClip(audio_path)
            
            # For moviepy 2.x, use with_audio() method
            # The video duration will determine the final length
            final_clip = video_clip.with_audio(audio_clip)
            
            # Write the final video
            final_clip.write_videofile(
                output_path,
                fps=fps,
                codec='libx264',
                audio_codec='aac',
                temp_audiofile='temp-audio.m4a',
                remove_temp=True,
                logger=None  # Suppress verbose output
            )
            
            # Clean up
            video_clip.close()
            audio_clip.close()
            final_clip.close()
            
            # Remove temporary video file
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            
            return True
            
        except Exception as e:
            print(f"Error creating video with audio: {e}")
            return False

def main():
    parser = argparse.ArgumentParser(description='Generate video with head motion from image and audio')
    parser.add_argument('--image', required=True, help='Input image path')
    parser.add_argument('--audio', required=True, help='Input audio path')
    parser.add_argument('--output', required=True, help='Output video path')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second')
    parser.add_argument('--duration', type=float, help='Video duration in seconds')
    
    # LivePortrait options
    parser.add_argument('--use-liveportrait', action='store_true', 
                       help='Use LivePortrait for lip sync (requires installation)')
    parser.add_argument('--liveportrait-path', type=str, default=None,
                       help='Path to LivePortrait repository')
    parser.add_argument('--liveportrait-driving', type=str, default=None,
                       help='Driving video for LivePortrait lip sync')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu', 'mps'],
                       help='Device for LivePortrait (cuda/cpu/mps)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return
    
    if not os.path.exists(args.audio):
        print(f"Error: Audio file not found: {args.audio}")
        return
    
    # Create generator and generate video
    generator = VideoGenerator(
        use_liveportrait=args.use_liveportrait,
        liveportrait_path=args.liveportrait_path,
        liveportrait_driving_video=args.liveportrait_driving,
        device=args.device
    )
    success = generator.generate_video(
        args.image, args.audio, args.output, args.fps, args.duration
    )
    
    if success:
        print("Video generation completed successfully!")
    else:
        print("Video generation failed!")

if __name__ == "__main__":
    main()
