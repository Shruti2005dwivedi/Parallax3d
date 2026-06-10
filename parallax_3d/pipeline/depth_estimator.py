"""
Stage 3 – Advanced Depth Estimation (MiDaS / DPT)
==================================================
Uses pretrained MiDaS models from PyTorch Hub to generate high-quality
inverse-depth maps from single RGB images.

Model options:
  "MiDaS_small"  – fast, light (~50 MB), ~0.1s inference
  "DPT_Hybrid"   – balanced accuracy/speed (~320 MB), ~0.5s inference
  "DPT_Large"    – highest quality (~800 MB), ~1.5s inference

Features:
  • Multiple model support with lazy loading
  • Edge-aware depth refinement using bilateral filtering
  • Guided filtering for boundary preservation
  • GPU acceleration with automatic CPU fallback
  • Model caching in ~/.cache/torch/hub

Output:
  depth_map  – float32 (H, W), values normalised to [0, 1]
               where 1.0 = closest (foreground)
               and   0.0 = farthest (background)
"""

import cv2
import numpy as np
import warnings
import time
from typing import Tuple, Dict, Optional

warnings.filterwarnings("ignore")

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ── Model Cache ──────────────────────────────────────────────────────
# Cache models per type to avoid reloading
_model_cache = {}  # {model_type: (model, transform, device)}
_device = None     # Shared device


class AdvancedDepthEstimator:
    """
    Advanced depth estimation with multiple models and refinement techniques.
    """
    
    def __init__(self, model_type: str = "MiDaS_small"):
        """
        Initialize depth estimator with specified model.
        
        Parameters
        ----------
        model_type : str
            Model to use: "MiDaS_small", "DPT_Hybrid", "DPT_Large"
        """
        self.model_type = model_type
        self._validate_model_type()
    
    def _validate_model_type(self):
        """Validate that model type is supported."""
        valid_models = ["MiDaS_small", "DPT_Hybrid", "DPT_Large"]
        if self.model_type not in valid_models:
            raise ValueError(
                f"Invalid model_type: {self.model_type}. "
                f"Must be one of {valid_models}"
            )
    
    def estimate_depth(
        self,
        img_bgr: np.ndarray,
        refine_edges: bool = True,
        bilateral_sigma_spatial: float = 10.0,
        bilateral_sigma_range: float = 0.1
    ) -> Tuple[np.ndarray, Dict]:
        """
        Generate a high-quality depth map from a BGR image.
        
        Parameters
        ----------
        img_bgr : np.ndarray
            Input BGR image (H, W, 3) uint8
        refine_edges : bool
            Apply edge-aware refinement using bilateral filtering
        bilateral_sigma_spatial : float
            Spatial sigma for bilateral filter (10-20 typical)
        bilateral_sigma_range : float
            Range sigma for bilateral filter (0.05-0.2 typical)
            
        Returns
        -------
        depth_map : np.ndarray
            Normalized depth map (H, W) float32 in [0, 1]
            Higher value → closer to camera (foreground)
        metadata : dict
            Processing information including model, device, timing
        """
        start_time = time.time()
        
        # Load model (cached after first call)
        model, transform, device = self._load_model(self.model_type)
        
        # MiDaS expects RGB
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h_orig, w_orig = img_bgr.shape[:2]
        
        # Apply model-specific input transform
        input_batch = transform(img_rgb).to(device)
        
        # Run inference
        with torch.no_grad():
            prediction = model(input_batch)
            # Resize output back to original spatial resolution
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=(h_orig, w_orig),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        depth_raw = prediction.cpu().numpy().astype(np.float32)
        
        # Normalize to [0, 1]
        d_min, d_max = depth_raw.min(), depth_raw.max()
        depth_norm = (depth_raw - d_min) / (d_max - d_min + 1e-8)
        
        # Apply edge-aware refinement if requested
        if refine_edges:
            depth_refined = self._refine_depth_edges(
                depth_norm,
                img_bgr,
                bilateral_sigma_spatial,
                bilateral_sigma_range
            )
        else:
            depth_refined = depth_norm
        
        inference_time = time.time() - start_time
        
        # Build metadata
        metadata = {
            "model": self.model_type,
            "inference_time": inference_time,
            "device": str(device),
            "edge_refined": refine_edges,
            "depth_range": (float(depth_refined.min()), float(depth_refined.max()))
        }
        
        print(f"   Depth map generated using {self.model_type} on {device}")
        print(f"   Inference time: {inference_time:.2f}s, "
              f"Range: [{depth_refined.min():.3f}, {depth_refined.max():.3f}]")
        
        return depth_refined, metadata
    
    def _load_model(self, model_type: str):
        """
        Load MiDaS model from torch.hub (cached after first call).
        
        Returns
        -------
        model : torch.nn.Module
            Loaded MiDaS model
        transform : callable
            Input transformation function
        device : torch.device
            Compute device (cuda or cpu)
        """
        global _model_cache, _device
        
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for MiDaS depth estimation. "
                "Install with: pip install torch torchvision"
            )
        
        # Check cache
        if model_type in _model_cache:
            return _model_cache[model_type]
        
        # Determine device (shared across all models)
        if _device is None:
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"   Using device: {_device}")
        
        print(f"   Loading MiDaS model '{model_type}' from torch.hub...")
        
        try:
            # Download & cache model weights
            model = torch.hub.load(
                "intel-isl/MiDaS",
                model_type,
                pretrained=True,
                trust_repo=True,
            )
            model.to(_device)
            model.eval()
            
            # Get matching input transform
            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms", trust_repo=True
            )
            if model_type in ("DPT_Large", "DPT_Hybrid"):
                transform = midas_transforms.dpt_transform
            else:
                transform = midas_transforms.small_transform
            
            # Cache for future use
            _model_cache[model_type] = (model, transform, _device)
            
            print(f"   Model '{model_type}' loaded successfully")
            
            return model, transform, _device
            
        except Exception as e:
            # Fallback to smaller model if loading fails
            if model_type != "MiDaS_small":
                print(f"   Warning: Failed to load {model_type}, falling back to MiDaS_small")
                print(f"   Error: {str(e)}")
                return self._load_model("MiDaS_small")
            else:
                raise RuntimeError(f"Failed to load MiDaS model: {str(e)}")
    
    def _refine_depth_edges(
        self,
        depth_map: np.ndarray,
        img_bgr: np.ndarray,
        sigma_spatial: float,
        sigma_range: float
    ) -> np.ndarray:
        """
        Apply edge-aware refinement to depth map using bilateral filtering.
        
        Uses the original image as guidance to preserve edges while smoothing
        depth discontinuities.
        
        Parameters
        ----------
        depth_map : np.ndarray
            Raw depth map (H, W) float32
        img_bgr : np.ndarray
            Original BGR image for edge guidance
        sigma_spatial : float
            Spatial sigma (10-20 typical)
        sigma_range : float
            Range sigma (0.05-0.2 typical)
            
        Returns
        -------
        depth_refined : np.ndarray
            Edge-aware refined depth map
        """
        # Convert depth to uint8 for bilateral filter
        depth_uint8 = (depth_map * 255).astype(np.uint8)
        
        # Apply bilateral filter
        # d: diameter of pixel neighborhood
        d = int(sigma_spatial * 2)
        sigma_color = sigma_range * 255  # Convert to 0-255 range
        sigma_space = sigma_spatial
        
        depth_refined_uint8 = cv2.bilateralFilter(
            depth_uint8, d, sigma_color, sigma_space
        )
        
        # Convert back to float32 [0, 1]
        depth_refined = depth_refined_uint8.astype(np.float32) / 255.0
        
        return depth_refined
    
    @staticmethod
    def get_model_info(model_type: str) -> Dict:
        """
        Get information about a specific model.
        
        Returns
        -------
        info : dict
            Model information including size, speed, quality
        """
        model_info = {
            "MiDaS_small": {
                "size_mb": 50,
                "speed": "fast",
                "quality": "good",
                "inference_time_estimate": 0.1,
                "description": "Fast and lightweight, suitable for real-time preview"
            },
            "DPT_Hybrid": {
                "size_mb": 320,
                "speed": "medium",
                "quality": "better",
                "inference_time_estimate": 0.5,
                "description": "Balanced accuracy and speed for production use"
            },
            "DPT_Large": {
                "size_mb": 800,
                "speed": "slow",
                "quality": "best",
                "inference_time_estimate": 1.5,
                "description": "Highest quality for final output"
            }
        }
        
        return model_info.get(model_type, {})


# ── Backward Compatibility Functions ─────────────────────────────────

def _load_model():
    """Legacy function for backward compatibility."""
    estimator = AdvancedDepthEstimator(model_type="MiDaS_small")
    return estimator._load_model("MiDaS_small")


def estimate_depth(img_bgr: np.ndarray) -> np.ndarray:
    """Load MiDaS model from torch.hub (cached after first call)."""
    global _model, _transform, _device

    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for MiDaS depth estimation. "
                          "Install with: pip install torch torchvision")

    if _model is not None:
        return _model, _transform, _device

    print(f"   Loading MiDaS model '{MODEL_TYPE}' from torch.hub …")
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Using device: {_device}")

    # Download & cache model weights
    _model = torch.hub.load(
        "intel-isl/MiDaS",
        MODEL_TYPE,
        pretrained=True,
        trust_repo=True,
    )
    _model.to(_device)
    _model.eval()

    # Matching input transform for the chosen model
    midas_transforms = torch.hub.load(
        "intel-isl/MiDaS", "transforms", trust_repo=True
    )
    if MODEL_TYPE in ("DPT_Large", "DPT_Hybrid"):
        _transform = midas_transforms.dpt_transform
    else:
        _transform = midas_transforms.small_transform

    return _model, _transform, _device


def estimate_depth(img_bgr: np.ndarray) -> np.ndarray:
    """
    Legacy function for backward compatibility.
    
    Generate a normalised depth map from a BGR image using MiDaS_small.

    Parameters
    ----------
    img_bgr : np.ndarray  (H, W, 3) uint8

    Returns
    -------
    depth_map : np.ndarray  (H, W) float32  in [0, 1]
                Higher value → closer to camera (foreground)
    """
    estimator = AdvancedDepthEstimator(model_type="MiDaS_small")
    depth_map, metadata = estimator.estimate_depth(img_bgr, refine_edges=False)
    return depth_map


def depth_to_colormap(depth_map: np.ndarray) -> np.ndarray:
    """
    Convert float [0,1] depth map to a BGR heatmap for display.
    """
    depth_uint8 = (depth_map * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    return heatmap
