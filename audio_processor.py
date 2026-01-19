import librosa
import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt
import soundfile as sf
from typing import Tuple, List, Dict
from sklearn.cluster import KMeans

class AudioProcessor:
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
        self.viseme_map = self._initialize_viseme_map()
        
    def _initialize_viseme_map(self) -> Dict[str, np.ndarray]:
        """Initialize phoneme-to-viseme mapping with mouth landmark offsets."""
        return {
            'silence': np.array([0.0, 0.0]),  # Closed mouth
            'AA': np.array([0.8, 0.3]),  # 'father' - wide open
            'EE': np.array([0.3, 0.6]),  # 'see' - wide smile
            'OO': np.array([0.5, 0.2]),  # 'you' - rounded
            'M': np.array([0.0, 0.0]),   # 'mom' - closed
            'F': np.array([0.2, 0.4]),   # 'five' - teeth on lip
            'TH': np.array([0.3, 0.5]),  # 'the' - tongue visible
            'S': np.array([0.1, 0.3]),   # 'see' - narrow opening
        }
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file and return waveform and sample rate."""
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            return audio, sr
        except Exception as e:
            raise ValueError(f"Error loading audio file: {e}")
    
    def extract_features(self, audio: np.ndarray) -> dict:
        """Extract audio features for animation."""
        features = {}
        
        # Energy envelope for head motion intensity
        features['energy'] = self._compute_energy(audio)
        
        # Spectral centroid for brightness (affects expression)
        features['spectral_centroid'] = self._compute_spectral_centroid(audio)
        
        # Zero crossing rate for consonant detection
        features['zcr'] = self._compute_zero_crossing_rate(audio)
        
        # MFCCs for phoneme-like features
        features['mfcc'] = self._compute_mfcc(audio)
        
        # Tempo and beat tracking for rhythm
        features['tempo'], features['beats'] = self._compute_tempo(audio)
        
        return features
    
    def _compute_energy(self, audio: np.ndarray, frame_length: int = 2048, hop_length: int = 256) -> np.ndarray:
        """Compute energy envelope of audio with higher temporal resolution."""
        energy = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        return energy
    
    def _compute_spectral_centroid(self, audio: np.ndarray, hop_length: int = 256) -> np.ndarray:
        """Compute spectral centroid for brightness analysis."""
        centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate, hop_length=hop_length)[0]
        return centroid
    
    def _compute_zero_crossing_rate(self, audio: np.ndarray, frame_length: int = 2048, hop_length: int = 256) -> np.ndarray:
        """Compute zero crossing rate for consonant detection."""
        zcr = librosa.feature.zero_crossing_rate(audio, frame_length=frame_length, hop_length=hop_length)[0]
        return zcr
    
    def _compute_mfcc(self, audio: np.ndarray, n_mfcc: int = 13, hop_length: int = 256) -> np.ndarray:
        """Compute MFCC features for phoneme-like analysis."""
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=n_mfcc, hop_length=hop_length)
        return mfcc
    
    def _compute_tempo(self, audio: np.ndarray) -> Tuple[float, np.ndarray]:
        """Compute tempo and beat positions."""
        tempo, beats = librosa.beat.beat_track(y=audio, sr=self.sample_rate)
        return tempo, beats
    
    def get_head_motion_params(self, features: dict, fps: int = 30) -> dict:
        """Generate head motion parameters from audio features with stabilization."""
        # Normalize features to [0, 1] range
        energy = self._normalize(features['energy'])
        centroid = self._normalize(features['spectral_centroid'])
        zcr = self._normalize(features['zcr'])
        
        # Apply low-pass filter to remove high-frequency jitter
        energy_filtered = self._low_pass_filter(energy, cutoff=2.0, fs=fps)
        centroid_filtered = self._low_pass_filter(centroid, cutoff=1.5, fs=fps)
        zcr_filtered = self._low_pass_filter(zcr, cutoff=1.0, fs=fps)
        
        # Generate motion parameters with REDUCED amplitudes (60-70% reduction)
        raw_motion = {
            'nod': energy_filtered * 0.08,      # Reduced from 0.3 to 0.08 (73% reduction)
            'tilt': centroid_filtered * 0.05,   # Reduced from 0.2 to 0.05 (75% reduction)
            'turn': zcr_filtered * 0.04,        # Reduced from 0.15 to 0.04 (73% reduction)
            'raise_eyebrows': energy_filtered * 0.1,
            'blink': self._generate_blinks(len(energy), fps),
        }
        
        # Apply Kalman filtering for temporal consistency
        motion_params = {}
        for key, values in raw_motion.items():
            if key != 'blink':  # Don't filter blinks
                motion_params[key] = self._kalman_filter(values)
            else:
                motion_params[key] = values
        
        # Apply additional velocity constraints
        motion_params = self._apply_velocity_constraints(motion_params, fps)
        
        return motion_params
    
    def _low_pass_filter(self, data: np.ndarray, cutoff: float, fs: float, order: int = 4) -> np.ndarray:
        """Apply Butterworth low-pass filter to remove high-frequency noise."""
        nyquist = 0.5 * fs
        normal_cutoff = cutoff / nyquist
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        filtered_data = filtfilt(b, a, data)
        return filtered_data
    
    def _kalman_filter(self, measurements: np.ndarray, process_variance: float = 1e-5, 
                       measurement_variance: float = 0.01) -> np.ndarray:
        """Apply 1D Kalman filter for smooth motion estimation."""
        n = len(measurements)
        estimates = np.zeros(n)
        prediction_errors = np.zeros(n)
        estimation_errors = np.zeros(n)
        
        # Initialize
        estimates[0] = measurements[0]
        estimation_errors[0] = 1.0
        
        for i in range(1, n):
            # Prediction
            prediction = estimates[i-1]
            prediction_error = estimation_errors[i-1] + process_variance
            
            # Update
            kalman_gain = prediction_error / (prediction_error + measurement_variance)
            estimates[i] = prediction + kalman_gain * (measurements[i] - prediction)
            estimation_errors[i] = (1 - kalman_gain) * prediction_error
        
        return estimates
    
    def _apply_velocity_constraints(self, motion_params: dict, fps: int, 
                                    max_velocity: float = 0.05) -> dict:
        """Constrain motion velocity to prevent sudden jumps."""
        constrained_params = {}
        
        for key, values in motion_params.items():
            if key == 'blink':  # Skip blinks
                constrained_params[key] = values
                continue
                
            constrained = np.zeros_like(values)
            constrained[0] = values[0]
            
            for i in range(1, len(values)):
                delta = values[i] - constrained[i-1]
                # Limit velocity
                if abs(delta) > max_velocity:
                    delta = np.sign(delta) * max_velocity
                constrained[i] = constrained[i-1] + delta
            
            constrained_params[key] = constrained
        
        return constrained_params
    
    def extract_visemes(self, audio: np.ndarray) -> np.ndarray:
        """Extract viseme sequence from audio using MFCC clustering."""
        # Compute MFCCs with higher temporal resolution
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13, hop_length=256)
        
        # Transpose for clustering (samples x features)
        mfcc_features = mfcc.T
        
        # Normalize features
        mfcc_mean = np.mean(mfcc_features, axis=0)
        mfcc_std = np.std(mfcc_features, axis=0) + 1e-8
        mfcc_normalized = (mfcc_features - mfcc_mean) / mfcc_std
        
        # Cluster into viseme categories (8 clusters for basic visemes)
        n_visemes = 8
        kmeans = KMeans(n_clusters=n_visemes, random_state=42, n_init=10)
        viseme_labels = kmeans.fit_predict(mfcc_normalized)
        
        # Compute energy to detect silence
        energy = librosa.feature.rms(y=audio, hop_length=256)[0]
        energy_threshold = np.percentile(energy, 20)  # Bottom 20% is silence
        
        # Override low-energy frames as silence
        viseme_labels[energy < energy_threshold] = 0  # 0 = silence
        
        return viseme_labels
    
    def get_mouth_animation_params(self, viseme_labels: np.ndarray, 
                                   audio_energy: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate mouth animation parameters from viseme labels."""
        n_frames = len(viseme_labels)
        
        # Map viseme labels to mouth opening parameters
        mouth_open_vertical = np.zeros(n_frames)
        mouth_open_horizontal = np.zeros(n_frames)
        
        # Define viseme-specific mouth shapes (normalized 0-1)
        viseme_shapes = {
            0: (0.0, 0.0),   # Silence - closed
            1: (0.7, 0.3),   # Open vowel (AA)
            2: (0.3, 0.6),   # Wide vowel (EE)
            3: (0.5, 0.2),   # Rounded vowel (OO)
            4: (0.0, 0.0),   # Bilabial (M, P, B)
            5: (0.2, 0.4),   # Labiodental (F, V)
            6: (0.3, 0.5),   # Dental (TH)
            7: (0.15, 0.35), # Alveolar (S, T, D)
        }
        
        for i in range(n_frames):
            label = viseme_labels[i]
            vertical, horizontal = viseme_shapes.get(label, (0.0, 0.0))
            
            # Modulate by audio energy for natural variation
            energy_factor = min(1.0, audio_energy[i] * 1.5)
            mouth_open_vertical[i] = vertical * energy_factor
            mouth_open_horizontal[i] = horizontal * energy_factor
        
        # Smooth mouth movements
        mouth_open_vertical = self._smooth_motion(mouth_open_vertical, fps=30)
        mouth_open_horizontal = self._smooth_motion(mouth_open_horizontal, fps=30)
        
        return {
            'mouth_open_vertical': mouth_open_vertical,
            'mouth_open_horizontal': mouth_open_horizontal
        }
    
    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array to [0, 1] range."""
        arr_min, arr_max = arr.min(), arr.max()
        if arr_max - arr_min > 0:
            return (arr - arr_min) / (arr_max - arr_min)
        return np.zeros_like(arr)
    
    def _smooth_motion(self, motion: np.ndarray, fps: int, smoothing_factor: float = 0.85) -> np.ndarray:
        """Apply stronger exponential smoothing to motion parameters."""
        smoothed = np.zeros_like(motion)
        smoothed[0] = motion[0]
        for i in range(1, len(motion)):
            smoothed[i] = smoothing_factor * smoothed[i-1] + (1 - smoothing_factor) * motion[i]
        return smoothed
    
    def _generate_blinks(self, length: int, fps: int) -> np.ndarray:
        """Generate natural blinking pattern."""
        blinks = np.zeros(length)
        # Average blink rate: ~15-20 blinks per minute
        blink_interval = int(fps * 3.5)  # Average every 3.5 seconds
        blink_duration = int(fps * 0.15)  # 150ms duration
        
        for i in range(blink_interval, length, blink_interval):
            if i + blink_duration < length:
                # Create blink shape
                blink_shape = np.sin(np.linspace(0, np.pi, blink_duration))
                blinks[i:i+blink_duration] = blink_shape
        
        return blinks
    
    def align_features_to_video(self, features: dict, video_length: float, fps: int) -> dict:
        """Align audio features to video timeline."""
        aligned_features = {}
        
        for key, feature in features.items():
            if len(feature.shape) == 1:  # 1D features
                target_length = int(video_length * fps)
                aligned_features[key] = np.interp(
                    np.linspace(0, len(feature)-1, target_length),
                    np.arange(len(feature)),
                    feature
                )
            else:  # Multi-dimensional features
                target_length = int(video_length * fps)
                aligned_feature = np.zeros((feature.shape[0], target_length))
                for i in range(feature.shape[0]):
                    aligned_feature[i] = np.interp(
                        np.linspace(0, len(feature[i])-1, target_length),
                        np.arange(len(feature[i])),
                        feature[i]
                    )
                aligned_features[key] = aligned_feature
        
        return aligned_features
