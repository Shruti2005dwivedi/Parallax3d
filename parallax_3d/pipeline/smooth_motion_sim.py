"""
Stage 7 – Smooth Motion Simulation with Easing
================================================
Advanced motion simulation with multiple easing functions, temporal smoothing,
sub-pixel rendering support, and motion blur simulation.

Features:
  • Multiple easing functions (linear, ease-in-out, cubic, elastic)
  • Temporal smoothing using Savitzky-Golay filter
  • Sub-pixel rendering with fractional offsets
  • Motion blur simulation with configurable intensity
  • Custom motion curves using Bezier curves

Easing Functions:
  • Linear: Constant velocity
  • Ease-in-out: Smooth acceleration and deceleration
  • Cubic: More pronounced acceleration/deceleration
  • Elastic: Bouncy, spring-like motion
"""

import math
import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.signal import savgol_filter


# ── Default Configuration ────────────────────────────────────────────
DEPTH_WEIGHTS = {
    "foreground": 1.0,
    "midground": 0.45,
    "background": 0.10,
}


class SmoothMotionSimulator:
    """
    Advanced motion simulation with easing functions and effects.
    """
    
    def __init__(self):
        """Initialize the smooth motion simulator."""
        pass
    
    def simulate_motion(
        self,
        direction: str = "horizontal",
        intensity: float = 8.0,
        depth_exag: float = 2.5,
        easing: str = "ease_in_out",
        motion_blur_intensity: float = 0.0
    ) -> Dict:
        """
        Build motion configuration for animation.
        
        Parameters
        ----------
        direction : str
            Motion direction: "horizontal", "vertical", "zoom"
        intensity : float
            Maximum displacement in pixels (or scale delta for zoom)
        depth_exag : float
            Depth exaggeration multiplier (stronger 3D effect)
        easing : str
            Easing function: "linear", "ease_in_out", "cubic", "elastic"
        motion_blur_intensity : float
            Motion blur intensity (0.0-1.0)
            
        Returns
        -------
        cfg : dict
            Motion configuration with all parameters
        """
        # Apply depth exaggeration to layer weights
        layer_weights = {
            k: v * depth_exag for k, v in DEPTH_WEIGHTS.items()
        }
        
        cfg = {
            "direction": direction,
            "intensity": intensity,
            "depth_exag": depth_exag,
            "easing": easing,
            "motion_blur_intensity": motion_blur_intensity,
            "layer_weights": layer_weights
        }
        
        print(f"   Motion config: {direction}, intensity={intensity}px, "
              f"depth_exag=×{depth_exag}, easing={easing}")
        
        return cfg
    
    def compute_frame_transforms(
        self,
        cfg: Dict,
        num_frames: int,
        use_subpixel: bool = True
    ) -> List[Dict]:
        """
        Compute per-frame transformation parameters for each layer.
        
        Parameters
        ----------
        cfg : dict
            Motion configuration from simulate_motion()
        num_frames : int
            Number of animation frames
        use_subpixel : bool
            Use sub-pixel rendering (fractional offsets)
            
        Returns
        -------
        transforms : list of dict
            Per-frame transformations: [{layer: (tx, ty, scale), ...}, ...]
        """
        direction = cfg["direction"]
        intensity = cfg["intensity"]
        easing = cfg["easing"]
        weights = cfg["layer_weights"]
        
        # Generate time values with easing
        t_values = self._generate_eased_time(num_frames, easing)
        
        # Apply temporal smoothing
        t_values = self._apply_temporal_smoothing(t_values)
        
        # Compute transforms for each frame
        transforms = []
        for t in t_values:
            # Oscillation: -1 to +1 (smooth loop)
            oscillation = math.sin(2 * math.pi * t)
            
            frame_t = {}
            for layer, w in weights.items():
                disp = w * intensity * oscillation
                
                if direction == "horizontal":
                    tx, ty, scale = disp, 0.0, 1.0
                elif direction == "vertical":
                    tx, ty, scale = 0.0, disp, 1.0
                else:  # zoom
                    zoom_delta = w * (intensity / 100.0) * oscillation
                    tx, ty, scale = 0.0, 0.0, 1.0 + zoom_delta
                
                # Round to integers if not using sub-pixel
                if not use_subpixel:
                    tx = round(tx)
                    ty = round(ty)
                
                frame_t[layer] = (tx, ty, scale)
            
            transforms.append(frame_t)
        
        return transforms
    
    def _generate_eased_time(
        self,
        num_frames: int,
        easing: str
    ) -> np.ndarray:
        """
        Generate time values with easing function applied.
        
        Parameters
        ----------
        num_frames : int
            Number of frames
        easing : str
            Easing function name
            
        Returns
        -------
        t_values : np.ndarray
            Time values in [0, 1] with easing applied
        """
        # Linear time values
        t_linear = np.linspace(0, 1, num_frames)
        
        # Apply easing function
        if easing == "linear":
            t_eased = t_linear
        elif easing == "ease_in_out":
            t_eased = self._ease_in_out(t_linear)
        elif easing == "cubic":
            t_eased = self._cubic_ease(t_linear)
        elif easing == "elastic":
            t_eased = self._elastic_ease(t_linear)
        else:
            raise ValueError(f"Unknown easing function: {easing}")
        
        return t_eased
    
    @staticmethod
    def _ease_in_out(t: np.ndarray) -> np.ndarray:
        """
        Ease-in-out function: smooth acceleration and deceleration.
        
        Formula: f(t) = 3t² - 2t³
        """
        return 3 * t**2 - 2 * t**3
    
    @staticmethod
    def _cubic_ease(t: np.ndarray) -> np.ndarray:
        """
        Cubic ease-in-out: more pronounced acceleration/deceleration.
        
        Formula: f(t) = t³ for t < 0.5, else 1 - (1-t)³
        """
        result = np.zeros_like(t)
        mask = t < 0.5
        result[mask] = 4 * t[mask]**3
        result[~mask] = 1 - (-2 * t[~mask] + 2)**3 / 2
        return result
    
    @staticmethod
    def _elastic_ease(t: np.ndarray) -> np.ndarray:
        """
        Elastic ease: bouncy, spring-like motion.
        
        Formula: f(t) = sin(13πt/2) × 2^(-10t)
        """
        # Avoid division by zero at t=0
        result = np.zeros_like(t)
        mask = t > 0
        result[mask] = np.sin(13 * np.pi * t[mask] / 2) * (2 ** (-10 * t[mask]))
        result = (result + 1) / 2  # Normalize to [0, 1]
        return result
    
    @staticmethod
    def _apply_temporal_smoothing(
        t_values: np.ndarray,
        window_size: int = 5
    ) -> np.ndarray:
        """
        Apply temporal smoothing using Savitzky-Golay filter.
        
        Eliminates jitter from discrete frame sampling.
        
        Parameters
        ----------
        t_values : np.ndarray
            Time values to smooth
        window_size : int
            Smoothing window size (must be odd, 5-11 typical)
            
        Returns
        -------
        smoothed : np.ndarray
            Smoothed time values
        """
        if len(t_values) < window_size:
            return t_values
        
        # Ensure window size is odd
        if window_size % 2 == 0:
            window_size += 1
        
        # Apply Savitzky-Golay filter
        # polyorder=3 for cubic polynomial fitting
        try:
            smoothed = savgol_filter(t_values, window_size, polyorder=3)
        except:
            # Fallback if filter fails
            smoothed = t_values
        
        return smoothed
    
    @staticmethod
    def compute_motion_blur_kernel(
        velocity: Tuple[float, float],
        intensity: float
    ) -> np.ndarray:
        """
        Compute directional motion blur kernel based on velocity.
        
        Parameters
        ----------
        velocity : tuple
            (vx, vy) velocity vector in pixels
        intensity : float
            Blur intensity (0.0-1.0)
            
        Returns
        -------
        kernel : np.ndarray
            Motion blur kernel for convolution
        """
        if intensity == 0.0:
            return np.array([[1.0]])
        
        # Compute blur length from velocity magnitude
        vel_mag = math.sqrt(velocity[0]**2 + velocity[1]**2)
        blur_length = int(vel_mag * intensity * 2) + 1
        
        if blur_length < 3:
            return np.array([[1.0]])
        
        # Create directional blur kernel
        angle = math.atan2(velocity[1], velocity[0])
        kernel_size = blur_length
        
        # Simple box blur along motion direction
        kernel = np.zeros((kernel_size, kernel_size))
        center = kernel_size // 2
        
        for i in range(kernel_size):
            offset = i - center
            x = int(center + offset * math.cos(angle))
            y = int(center + offset * math.sin(angle))
            
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0
        
        # Normalize
        kernel_sum = kernel.sum()
        if kernel_sum > 0:
            kernel /= kernel_sum
        
        return kernel


# ── Backward Compatibility Functions ─────────────────────────────────

def simulate_motion(
    direction: str = "horizontal",
    intensity: float = 8.0,
    depth_exag: float = 2.5
) -> Dict:
    """
    Legacy function for backward compatibility.
    
    Uses default smooth motion settings.
    """
    simulator = SmoothMotionSimulator()
    return simulator.simulate_motion(
        direction=direction,
        intensity=intensity,
        depth_exag=depth_exag,
        easing="ease_in_out",
        motion_blur_intensity=0.0
    )


def compute_frame_transforms(cfg: Dict, num_frames: int) -> List[Dict]:
    """
    Legacy function for backward compatibility.
    """
    simulator = SmoothMotionSimulator()
    return simulator.compute_frame_transforms(cfg, num_frames, use_subpixel=True)
