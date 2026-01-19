import cv2
import numpy as np
from PIL import Image, ImageDraw
from typing import Tuple, List, Dict, Optional
import os

try:
    from liveportrait_lipsyncer import LivePortraitLipSyncIntegration
    LIVEPORTRAIT_AVAILABLE = True
except ImportError:
    LIVEPORTRAIT_AVAILABLE = False
    print("Info: LivePortrait not available, using viseme-based lip sync")

# Optional imports
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("Warning: dlib not available, using OpenCV for face detection")

try:
    import face_alignment
    FACE_ALIGNMENT_AVAILABLE = True
except ImportError:
    FACE_ALIGNMENT_AVAILABLE = False
    print("Warning: face_alignment not available")

class FaceAnimator:
    def __init__(self, use_liveportrait: bool = False, liveportrait_path: str = None, device: str = 'cuda'):
        # Initialize dlib detector if available
        if DLIB_AVAILABLE:
            self.detector = dlib.get_frontal_face_detector()
        else:
            # Use OpenCV's Haar Cascade as fallback
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.detector = cv2.CascadeClassifier(cascade_path)
        
        # Initialize face_alignment if available
        if FACE_ALIGNMENT_AVAILABLE:
            try:
                self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType._2D, flip_input=False)
            except:
                print("Warning: face_alignment initialization failed")
                self.fa = None
        else:
            self.fa = None
        
        self.predictor = None
        self.landmarks_model_path = "models/shape_predictor_68_face_landmarks.dat"
        
        # Load landmark predictor if available
        if DLIB_AVAILABLE and os.path.exists(self.landmarks_model_path):
            self.predictor = dlib.shape_predictor(self.landmarks_model_path)
        
        # Initialize LivePortrait for lip sync if requested
        self.use_liveportrait = use_liveportrait and LIVEPORTRAIT_AVAILABLE
        self.liveportrait_integration = None
        
        if self.use_liveportrait:
            try:
                self.liveportrait_integration = LivePortraitLipSyncIntegration(
                    liveportrait_path=liveportrait_path,
                    device=device
                )
                if self.liveportrait_integration.is_available():
                    print("✓ LivePortrait lip sync enabled")
                else:
                    print("⚠ LivePortrait initialization failed, using viseme-based lip sync")
                    self.use_liveportrait = False
            except Exception as e:
                print(f"⚠ Failed to initialize LivePortrait: {e}")
                print("  Falling back to viseme-based lip sync")
                self.use_liveportrait = False
    
    def detect_face(self, image: np.ndarray) -> Tuple[bool, np.ndarray]:
        """Detect face in image and return bounding box."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if DLIB_AVAILABLE:
            # Use dlib detector
            faces = self.detector(gray, 1)
            if len(faces) > 0:
                face = max(faces, key=lambda rect: rect.width() * rect.height())
                return True, np.array([face.left(), face.top(), face.right(), face.bottom()])
        else:
            # Use OpenCV Haar Cascade
            faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            if len(faces) > 0:
                # Use the largest face
                face = max(faces, key=lambda rect: rect[2] * rect[3])
                x, y, w, h = face
                return True, np.array([x, y, x + w, y + h])
        
        return False, np.array([0, 0, 0, 0])
    
    def get_landmarks(self, image: np.ndarray, face_rect: np.ndarray) -> np.ndarray:
        """Get facial landmarks."""
        if self.fa is not None:
            landmarks = self.fa.get_landmarks(image)
            if landmarks:
                return landmarks[0]
        
        # Fallback to dlib
        if DLIB_AVAILABLE and self.predictor is not None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            dlib_rect = dlib.rectangle(face_rect[0], face_rect[1], face_rect[2], face_rect[3])
            shape = self.predictor(gray, dlib_rect)
            landmarks = np.array([[p.x, p.y] for p in shape.parts()])
            return landmarks
        
        # Default landmarks if no predictor available
        h, w = image.shape[:2]
        return self._get_default_landmarks(w, h)
    
    def _get_default_landmarks(self, width: int, height: int) -> np.ndarray:
        """Generate default face landmarks based on typical proportions."""
        landmarks = np.zeros((68, 2))
        
        # Simplified landmark positions
        center_x, center_y = width // 2, height // 2
        
        # Jaw line (points 0-16)
        for i in range(17):
            angle = np.pi * (i / 16.0)
            landmarks[i] = [
                center_x + int(width * 0.3 * np.cos(angle)),
                center_y + int(height * 0.4 * np.sin(angle))
            ]
        
        # Right eyebrow (points 17-21)
        for i in range(5):
            landmarks[17 + i] = [
                center_x - int(width * 0.15) + i * int(width * 0.075),
                center_y - int(height * 0.15)
            ]
        
        # Left eyebrow (points 22-26)
        for i in range(5):
            landmarks[22 + i] = [
                center_x + int(width * 0.15) - i * int(width * 0.075),
                center_y - int(height * 0.15)
            ]
        
        # Nose bridge (points 27-30)
        for i in range(4):
            landmarks[27 + i] = [
                center_x,
                center_y - int(height * 0.05) + i * int(height * 0.05)
            ]
        
        # Nose bottom (points 31-35)
        for i in range(5):
            landmarks[31 + i] = [
                center_x - int(width * 0.05) + i * int(width * 0.025),
                center_y + int(height * 0.05)
            ]
        
        # Right eye (points 36-41)
        for i in range(6):
            angle = np.pi * (i / 6.0)
            landmarks[36 + i] = [
                center_x - int(width * 0.1) + int(width * 0.05 * np.cos(angle)),
                center_y - int(height * 0.05) + int(height * 0.025 * np.sin(angle))
            ]
        
        # Left eye (points 42-47)
        for i in range(6):
            angle = np.pi * (i / 6.0)
            landmarks[42 + i] = [
                center_x + int(width * 0.1) + int(width * 0.05 * np.cos(angle)),
                center_y - int(height * 0.05) + int(height * 0.025 * np.sin(angle))
            ]
        
        # Outer mouth (points 48-59)
        for i in range(12):
            angle = 2 * np.pi * (i / 12.0)
            landmarks[48 + i] = [
                center_x + int(width * 0.15 * np.cos(angle)),
                center_y + int(height * 0.15 * np.sin(angle))
            ]
        
        # Inner mouth (points 60-67)
        for i in range(8):
            angle = 2 * np.pi * (i / 8.0)
            landmarks[60 + i] = [
                center_x + int(width * 0.08 * np.cos(angle)),
                center_y + int(height * 0.08 * np.sin(angle))
            ]
        
        return landmarks
    
    def apply_head_motion(self, image: np.ndarray, landmarks: np.ndarray, 
                          motion_params: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """Apply head motion to image based on motion parameters with stabilization."""
        h, w = image.shape[:2]
        
        # Create transformation matrix based on motion parameters
        # REDUCED motion amplitudes for stability (70% reduction)
        # Nod (vertical rotation) - reduced range
        nod_angle = motion_params.get('nod', 0) * 7.5  # Reduced from 25 to 7.5 degrees
        
        # Tilt (side-to-side rotation) - reduced range
        tilt_angle = motion_params.get('tilt', 0) * 6.0  # Reduced from 20 to 6 degrees
        
        # Turn (left-right rotation) - simulate as horizontal shift
        turn_shift = motion_params.get('turn', 0) * 12  # Reduced from 40 to 12 pixels
        
        # Vertical shift for nodding
        nod_shift = motion_params.get('nod', 0) * 5  # Reduced from 15 to 5 pixels vertical
        
        # Apply transformations
        transformed_image = image.copy()
        transformed_landmarks = landmarks.copy()
        
        # 1. Apply head rotation (nod and tilt) with scale variation
        center = (w // 2, h // 2)
        
        # Add minimal zoom for depth effect (reduced for stability)
        scale = 1.0 + motion_params.get('nod', 0) * 0.015  # Reduced from 0.05 to 0.015
        
        # Create rotation matrix with scale
        rotation_matrix = cv2.getRotationMatrix2D(center, nod_angle - tilt_angle, scale)
        transformed_image = cv2.warpAffine(transformed_image, rotation_matrix, (w, h), 
                                          borderMode=cv2.BORDER_REPLICATE)
        
        # Transform landmarks
        ones = np.ones((landmarks.shape[0], 1))
        landmarks_homogeneous = np.hstack([landmarks, ones])
        transformed_landmarks = landmarks_homogeneous.dot(rotation_matrix.T)
        
        # 2. Apply turn (horizontal shift) and nod (vertical shift)
        M = np.float32([[1, 0, turn_shift], [0, 1, nod_shift]])
        transformed_image = cv2.warpAffine(transformed_image, M, (w, h), 
                                          borderMode=cv2.BORDER_REPLICATE)
        transformed_landmarks[:, 0] += turn_shift
        transformed_landmarks[:, 1] += nod_shift
        
        return transformed_image, transformed_landmarks
    
    def _apply_facial_changes(self, image: np.ndarray, landmarks: np.ndarray, 
                             eyebrow_raise: float, blink_amount: float) -> np.ndarray:
        """Apply facial feature changes - removed as it's too subtle."""
        # Removed pixel-level changes as they're not visible
        # Head motion and lip sync are more important
        return image
    
    def generate_lip_sync(self, image: np.ndarray, landmarks: np.ndarray, 
                         mouth_params: Dict[str, float]) -> np.ndarray:
        """Generate lip sync using landmark-based mouth animation with viseme shapes."""
        result = image.copy()
        h, w = result.shape[:2]
        
        # Mouth points (48-67: outer lip, 60-67: inner lip)
        if len(landmarks) < 68:
            return result
        
        # Get mouth animation parameters
        vertical_open = mouth_params.get('mouth_open_vertical', 0.0)
        horizontal_open = mouth_params.get('mouth_open_horizontal', 0.0)
        
        # Only animate if there's significant mouth movement
        if vertical_open < 0.05 and horizontal_open < 0.05:
            return result
        
        # Extract mouth landmarks
        outer_mouth = landmarks[48:60].copy()  # Outer lip contour
        inner_mouth = landmarks[60:68].copy()  # Inner lip contour
        
        # Calculate mouth center
        mouth_center = np.mean(outer_mouth, axis=0)
        
        # Apply landmark-based deformation for realistic lip movement
        # Vertical opening (jaw drop + upper lip raise)
        lower_lip_indices = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]  # Lower outer
        upper_lip_indices = [48, 49, 50, 51, 52, 53, 54]  # Upper portion
        
        modified_landmarks = landmarks.copy()
        
        # Move lower lip down
        for idx in [57, 58, 59, 48, 54, 55, 56]:  # Bottom lip points
            offset_y = vertical_open * 15  # Pixels to move down
            modified_landmarks[idx, 1] += offset_y
        
        # Move upper lip up slightly
        for idx in [51, 52, 53]:  # Top lip points
            offset_y = vertical_open * 5  # Pixels to move up
            modified_landmarks[idx, 1] -= offset_y
        
        # Horizontal opening (lip corners)
        for idx in [48, 54]:  # Lip corners
            direction = 1 if idx == 54 else -1
            offset_x = horizontal_open * 8 * direction  # Pixels to move horizontally
            modified_landmarks[idx, 0] += offset_x
        
        # Apply thin-plate spline warping for smooth deformation
        result = self._warp_mouth_region(image, landmarks[48:68], modified_landmarks[48:68])
        
        return result
    
    def _warp_mouth_region(self, image: np.ndarray, src_landmarks: np.ndarray, 
                          dst_landmarks: np.ndarray) -> np.ndarray:
        """Warp mouth region using landmark displacement."""
        h, w = image.shape[:2]
        result = image.copy()
        
        # Calculate bounding box around mouth
        x_min = int(max(0, np.min(src_landmarks[:, 0]) - 20))
        x_max = int(min(w, np.max(src_landmarks[:, 0]) + 20))
        y_min = int(max(0, np.min(src_landmarks[:, 1]) - 20))
        y_max = int(min(h, np.max(src_landmarks[:, 1]) + 20))
        
        if x_max <= x_min or y_max <= y_min:
            return result
        
        # Extract mouth region
        mouth_region = image[y_min:y_max, x_min:x_max].copy()
        region_h, region_w = mouth_region.shape[:2]
        
        if region_h == 0 or region_w == 0:
            return result
        
        # Adjust landmarks to region coordinates
        src_pts = src_landmarks - np.array([x_min, y_min])
        dst_pts = dst_landmarks - np.array([x_min, y_min])
        
        # Add corner points for stable warping
        corners_src = np.array([
            [0, 0], [region_w-1, 0], [0, region_h-1], [region_w-1, region_h-1],
            [region_w//2, 0], [region_w//2, region_h-1], [0, region_h//2], [region_w-1, region_h//2]
        ], dtype=np.float32)
        corners_dst = corners_src.copy()
        
        src_pts_full = np.vstack([src_pts, corners_src])
        dst_pts_full = np.vstack([dst_pts, corners_dst])
        
        # Create warping using piecewise affine transformation
        warped_region = self._piecewise_affine_warp(mouth_region, src_pts_full, dst_pts_full)
        
        # Blend warped region back with smooth mask
        mask = np.ones((region_h, region_w), dtype=np.float32)
        mask = cv2.GaussianBlur(mask, (15, 15), 8)
        mask = np.stack([mask] * 3, axis=2)
        
        result[y_min:y_max, x_min:x_max] = (warped_region * mask + 
                                            result[y_min:y_max, x_min:x_max] * (1 - mask)).astype(np.uint8)
        
        return result
    
    def _piecewise_affine_warp(self, image: np.ndarray, src_pts: np.ndarray, 
                               dst_pts: np.ndarray) -> np.ndarray:
        """Apply piecewise affine warping for smooth mouth deformation."""
        h, w = image.shape[:2]
        
        # Use simple displacement field for efficiency
        map_x = np.zeros((h, w), dtype=np.float32)
        map_y = np.zeros((h, w), dtype=np.float32)
        
        # Initialize with identity mapping
        for y in range(h):
            map_x[y, :] = np.arange(w)
            map_y[y, :] = y
        
        # Apply inverse distance weighted interpolation for displacement
        for y in range(h):
            for x in range(w):
                point = np.array([x, y], dtype=np.float32)
                
                # Calculate distances to all control points
                distances = np.sqrt(np.sum((src_pts - point) ** 2, axis=1))
                distances = np.maximum(distances, 1e-6)  # Avoid division by zero
                
                # Use only nearby points (within radius)
                radius = 50
                weights = np.where(distances < radius, 1.0 / (distances ** 2), 0.0)
                
                if np.sum(weights) > 0:
                    weights /= np.sum(weights)
                    
                    # Calculate displacement
                    displacement = np.sum(weights[:, np.newaxis] * (dst_pts - src_pts), axis=0)
                    map_x[y, x] = x + displacement[0]
                    map_y[y, x] = y + displacement[1]
        
        # Apply remapping
        warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        
        return warped
    
    def smooth_transitions(self, frames: List[np.ndarray], smoothing_factor: float = 0.7) -> List[np.ndarray]:
        """Apply temporal smoothing with bilateral filtering to reduce jitter."""
        if len(frames) <= 1:
            return frames
        
        smoothed_frames = [frames[0]]
        
        for i in range(1, len(frames)):
            prev_frame = smoothed_frames[-1]
            curr_frame = frames[i]
            
            # Weighted temporal average
            smoothed = cv2.addWeighted(
                prev_frame, smoothing_factor,
                curr_frame, 1 - smoothing_factor,
                0
            )
            
            # Apply subtle bilateral filter to preserve edges while smoothing
            smoothed = cv2.bilateralFilter(smoothed, d=5, sigmaColor=10, sigmaSpace=10)
            
            smoothed_frames.append(smoothed)
        
        return smoothed_frames
