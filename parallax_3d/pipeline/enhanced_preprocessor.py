"""
Enhanced Image Preprocessing Pipeline
======================================
Advanced preprocessing with adaptive denoising, multiple contrast enhancement
methods, color correction, and edge-preserving sharpening.

Features:
  • Adaptive denoising (Non-Local Means, bilateral, Gaussian)
  • Noise level detection using Laplacian variance
  • Multiple contrast enhancement methods (CLAHE, histogram eq, adaptive gamma)
  • Color correction (gray world, white balance)
  • Edge-preserving sharpening with configurable strength
  • Intelligent downsampling for high-resolution images
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional


# ── Default Configuration ────────────────────────────────────────
TARGET_SIZE = (640, 384)  # Width x Height (MiDaS-friendly)
MAX_IMAGE_SIZE = (1920, 1080)  # Trigger intelligent downsampling above this


class EnhancedPreprocessor:
    """
    Advanced image preprocessing with adaptive algorithms and multiple methods.
    """
    
    def __init__(self):
        """Initialize the enhanced preprocessor."""
        pass
    
    def preprocess(
        self,
        img_bgr: np.ndarray,
        target_size: Tuple[int, int] = TARGET_SIZE,
        denoise_method: str = "bilateral",
        denoise_strength: float = 0.5,
        contrast_method: str = "clahe",
        clip_limit: float = 2.0,
        sharpen_strength: float = 0.0,
        auto_color_correct: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Preprocess an image with advanced enhancement techniques.
        
        Parameters
        ----------
        img_bgr : np.ndarray
            Input BGR image (H, W, 3) uint8
        target_size : tuple
            Target resolution (width, height)
        denoise_method : str
            Denoising method: "nlm", "bilateral", "gaussian", "none"
        denoise_strength : float
            Denoising strength in [0.0, 1.0]
        contrast_method : str
            Contrast enhancement: "clahe", "hist_eq", "adaptive_gamma", "none"
        clip_limit : float
            CLAHE clip limit (1.0-10.0)
        sharpen_strength : float
            Sharpening strength in [0.0, 2.0]
        auto_color_correct : bool
            Apply automatic color correction
            
        Returns
        -------
        img_original : np.ndarray
            Resized original image (H, W, 3) uint8 BGR
        img_preprocessed : np.ndarray
            Enhanced image (H, W, 3) uint8 BGR
        metadata : dict
            Processing statistics and parameters
        """
        metadata = {
            "original_size": img_bgr.shape[:2],
            "target_size": target_size,
            "denoise_method": denoise_method,
            "contrast_method": contrast_method,
            "sharpen_strength": sharpen_strength,
            "color_corrected": auto_color_correct
        }
        
        # ── Step 1: Intelligent Downsampling ─────────────────────
        img_resized = self._intelligent_downsample(img_bgr, target_size)
        img_original = img_resized.copy()
        
        # ── Step 2: Noise Level Detection ───────────────────────
        noise_level = self._detect_noise_level(img_resized)
        metadata["noise_level"] = noise_level
        
        # ── Step 3: Adaptive Denoising ──────────────────────────
        img_denoised = self._apply_denoising(
            img_resized, denoise_method, denoise_strength, noise_level
        )
        
        # ── Step 4: Color Correction ────────────────────────────
        if auto_color_correct:
            img_color_corrected = self._apply_color_correction(img_denoised)
        else:
            img_color_corrected = img_denoised
        
        # ── Step 5: Contrast Enhancement ────────────────────────
        img_contrast = self._apply_contrast_enhancement(
            img_color_corrected, contrast_method, clip_limit
        )
        
        # ── Step 6: Sharpening ──────────────────────────────────
        if sharpen_strength > 0.0:
            img_preprocessed = self._apply_sharpening(img_contrast, sharpen_strength)
        else:
            img_preprocessed = img_contrast
        
        print(f"   Enhanced preprocessing complete  →  {target_size[0]}×{target_size[1]}")
        print(f"   Noise level: {noise_level:.1f}, Method: {denoise_method}, Contrast: {contrast_method}")
        
        return img_original, img_preprocessed, metadata
    
    def _intelligent_downsample(
        self,
        img: np.ndarray,
        target_size: Tuple[int, int]
    ) -> np.ndarray:
        """
        Intelligently downsample image with edge preservation.
        
        For high-resolution images (>1920x1080), applies Lanczos resampling
        with anti-aliasing. For smaller images, uses INTER_AREA.
        """
        h, w = img.shape[:2]
        
        # Check if image exceeds maximum size
        if h > MAX_IMAGE_SIZE[1] or w > MAX_IMAGE_SIZE[0]:
            # Use Lanczos for high-quality downsampling
            interpolation = cv2.INTER_LANCZOS4
        else:
            # Use INTER_AREA for standard downsampling
            interpolation = cv2.INTER_AREA
        
        img_resized = cv2.resize(img, target_size, interpolation=interpolation)
        return img_resized
    
    def _detect_noise_level(self, img: np.ndarray) -> float:
        """
        Detect noise level using Laplacian variance.
        
        Returns
        -------
        noise_level : float
            Estimated noise level. Higher values indicate less noise.
            Typical ranges:
            - > 500: Low noise
            - 100-500: Medium noise
            - < 100: High noise
        """
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Compute Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Variance of Laplacian
        variance = laplacian.var()
        
        return variance
    
    def _apply_denoising(
        self,
        img: np.ndarray,
        method: str,
        strength: float,
        noise_level: float
    ) -> np.ndarray:
        """
        Apply adaptive denoising based on detected noise level and method.
        
        Parameters
        ----------
        method : str
            "nlm" (Non-Local Means), "bilateral", "gaussian", "none"
        strength : float
            Denoising strength in [0.0, 1.0]
        noise_level : float
            Detected noise level from Laplacian variance
        """
        if method == "none" or strength == 0.0:
            return img
        
        # Adaptive method selection based on noise level if method is "auto"
        if method == "auto":
            if noise_level < 100:
                method = "nlm"
            elif noise_level < 500:
                method = "bilateral"
            else:
                method = "gaussian"
        
        if method == "nlm":
            # Non-Local Means Denoising
            h = int(10 * strength)  # Filter strength (5-15 typical)
            img_denoised = cv2.fastNlMeansDenoisingColored(
                img,
                None,
                h=h,
                hColor=h,
                templateWindowSize=7,
                searchWindowSize=21
            )
        
        elif method == "bilateral":
            # Bilateral Filtering
            d = 9  # Diameter of pixel neighborhood
            sigma_color = 75 * strength
            sigma_space = 75 * strength
            img_denoised = cv2.bilateralFilter(
                img, d, sigma_color, sigma_space
            )
        
        elif method == "gaussian":
            # Gaussian Blur
            ksize = 3 if strength < 0.5 else 5
            sigma = 1.0 * strength
            img_denoised = cv2.GaussianBlur(img, (ksize, ksize), sigma)
        
        else:
            raise ValueError(f"Unknown denoising method: {method}")
        
        return img_denoised
    
    def _apply_color_correction(self, img: np.ndarray) -> np.ndarray:
        """
        Apply automatic color correction using gray world algorithm.
        
        The gray world algorithm assumes that the average color in an image
        should be gray. It adjusts the color channels to achieve this.
        """
        # Compute mean of each channel
        mean_b = np.mean(img[:, :, 0])
        mean_g = np.mean(img[:, :, 1])
        mean_r = np.mean(img[:, :, 2])
        
        # Compute gray reference (average of all channels)
        gray_ref = (mean_b + mean_g + mean_r) / 3.0
        
        # Compute scaling factors
        scale_b = gray_ref / (mean_b + 1e-6)
        scale_g = gray_ref / (mean_g + 1e-6)
        scale_r = gray_ref / (mean_r + 1e-6)
        
        # Apply scaling with clipping
        img_corrected = img.astype(np.float32)
        img_corrected[:, :, 0] = np.clip(img_corrected[:, :, 0] * scale_b, 0, 255)
        img_corrected[:, :, 1] = np.clip(img_corrected[:, :, 1] * scale_g, 0, 255)
        img_corrected[:, :, 2] = np.clip(img_corrected[:, :, 2] * scale_r, 0, 255)
        
        return img_corrected.astype(np.uint8)
    
    def _apply_contrast_enhancement(
        self,
        img: np.ndarray,
        method: str,
        clip_limit: float
    ) -> np.ndarray:
        """
        Apply contrast enhancement using specified method.
        
        Parameters
        ----------
        method : str
            "clahe", "hist_eq", "adaptive_gamma", "none"
        clip_limit : float
            CLAHE clip limit (1.0-10.0)
        """
        if method == "none":
            return img
        
        if method == "clahe":
            # CLAHE in LAB color space
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            img_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        elif method == "hist_eq":
            # Histogram Equalization in YCrCb color space
            ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            img_enhanced = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        
        elif method == "adaptive_gamma":
            # Adaptive Gamma Correction based on histogram
            img_enhanced = self._adaptive_gamma_correction(img)
        
        else:
            raise ValueError(f"Unknown contrast method: {method}")
        
        return img_enhanced
    
    def _adaptive_gamma_correction(self, img: np.ndarray) -> np.ndarray:
        """
        Apply adaptive gamma correction based on image histogram.
        
        Automatically determines optimal gamma value based on image brightness.
        """
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Compute mean brightness
        mean_brightness = np.mean(gray) / 255.0
        
        # Determine gamma value
        # Dark images (mean < 0.4): gamma > 1 (brighten)
        # Bright images (mean > 0.6): gamma < 1 (darken)
        # Normal images: gamma ≈ 1
        if mean_brightness < 0.4:
            gamma = 1.5
        elif mean_brightness > 0.6:
            gamma = 0.7
        else:
            gamma = 1.0
        
        # Apply gamma correction
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype(np.uint8)
        
        img_corrected = cv2.LUT(img, table)
        return img_corrected
    
    def _apply_sharpening(
        self,
        img: np.ndarray,
        strength: float
    ) -> np.ndarray:
        """
        Apply edge-preserving sharpening using unsharp masking.
        
        Parameters
        ----------
        strength : float
            Sharpening strength in [0.0, 2.0]
        """
        # Create Gaussian blurred version
        blurred = cv2.GaussianBlur(img, (0, 0), 3.0)
        
        # Unsharp mask: original + strength * (original - blurred)
        img_float = img.astype(np.float32)
        blurred_float = blurred.astype(np.float32)
        
        sharpened = img_float + strength * (img_float - blurred_float)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        return sharpened


# ── Backward Compatibility Function ──────────────────────────────
def preprocess_image(image_path: str):
    """
    Legacy function for backward compatibility.
    
    Uses default enhanced preprocessing settings.
    """
    preprocessor = EnhancedPreprocessor()
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    
    # Apply enhanced preprocessing with defaults
    img_original, img_preprocessed, metadata = preprocessor.preprocess(
        img,
        denoise_method="bilateral",
        denoise_strength=0.5,
        contrast_method="clahe",
        sharpen_strength=0.0,
        auto_color_correct=True
    )
    
    return img_original, img_preprocessed
