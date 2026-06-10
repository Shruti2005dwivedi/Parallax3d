"""
Stage 4 – Intelligent Image Segmentation
==========================================
Advanced segmentation with multiple methods, edge-aware refinement,
and boundary feathering for smooth layer transitions.

Methods:
  • Threshold-based: Fast, deterministic depth thresholding
  • K-Means clustering: Depth + color features for natural boundaries
  • GrabCut-based: Iterative graph-cut optimization for best accuracy

Features:
  • Morphological cleaning to remove small regions
  • Edge-aware mask refinement using guided filtering
  • Configurable boundary feathering for smooth alpha transitions
  • Quality metrics: boundary sharpness, region coherence, coverage balance
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional


# ── Default Configuration ────────────────────────────────────────────
FG_THRESH = 0.65    # Depth ≥ this → foreground
MID_THRESH = 0.35   # Depth ≥ this → midground (else background)
FEATHER_RADIUS = 15  # Gaussian blur radius for boundary feathering
MIN_REGION_SIZE = 100  # Remove regions smaller than this (pixels)


class IntelligentSegmenter:
    """
    Advanced segmentation with multiple methods and refinement techniques.
    """
    
    def __init__(self):
        """Initialize the intelligent segmenter."""
        pass
    
    def segment_layers(
        self,
        depth_map: np.ndarray,
        img_bgr: np.ndarray,
        method: str = "threshold",
        fg_threshold: float = FG_THRESH,
        mid_threshold: float = MID_THRESH,
        feather_radius: int = FEATHER_RADIUS,
        min_region_size: int = MIN_REGION_SIZE,
        edge_refine: bool = True
    ) -> Tuple[Dict, np.ndarray, Dict]:
        """
        Segment image into foreground, midground, and background layers.
        
        Parameters
        ----------
        depth_map : np.ndarray
            Normalized depth map (H, W) float32 in [0, 1]
        img_bgr : np.ndarray
            Original BGR image (H, W, 3) uint8
        method : str
            Segmentation method: "threshold", "kmeans", "grabcut"
        fg_threshold : float
            Foreground depth threshold (0.0-1.0)
        mid_threshold : float
            Midground depth threshold (0.0-1.0)
        feather_radius : int
            Boundary feathering radius in pixels (2-20)
        min_region_size : int
            Minimum region size to keep (10-1000 pixels)
        edge_refine : bool
            Apply edge-aware refinement
            
        Returns
        -------
        seg_masks : dict
            {"foreground": mask, "midground": mask, "background": mask}
            Each mask is uint8 (H, W) with values 0-255
        seg_vis : np.ndarray
            False-color visualization (H, W, 3) uint8
        metadata : dict
            Statistics and quality metrics
        """
        # Validate thresholds
        if fg_threshold <= mid_threshold:
            raise ValueError("fg_threshold must be greater than mid_threshold")
        
        # Apply segmentation method
        if method == "threshold":
            masks = self._threshold_segment(depth_map, fg_threshold, mid_threshold)
            print(f"   Segmentation via depth thresholds (fg≥{fg_threshold:.2f}, mid≥{mid_threshold:.2f})")
        
        elif method == "kmeans":
            masks = self._kmeans_segment(depth_map, img_bgr, k=3)
            print("   Segmentation via K-Means clustering (depth + LAB color)")
        
        elif method == "grabcut":
            masks = self._grabcut_segment(depth_map, img_bgr, fg_threshold, mid_threshold)
            print("   Segmentation via GrabCut (graph-cut optimization)")
        
        else:
            raise ValueError(f"Unknown segmentation method: {method}")
        
        # Morphological cleaning
        masks = self._morphological_clean(masks, min_region_size)
        
        # Edge-aware refinement
        if edge_refine:
            masks = self._edge_aware_refine(masks, img_bgr)
        
        # Boundary feathering
        masks = self._apply_feathering(masks, feather_radius)
        
        # Create visualization
        seg_vis = self._make_visualization(masks, img_bgr)
        
        # Compute quality metrics
        metadata = self._compute_quality_metrics(masks, depth_map, img_bgr)
        metadata["method"] = method
        metadata["fg_threshold"] = fg_threshold
        metadata["mid_threshold"] = mid_threshold
        metadata["feather_radius"] = feather_radius
        
        # Print statistics
        for name, m in masks.items():
            pct = 100 * (m > 0).sum() / m.size
            print(f"     {name:12s}: {pct:5.1f}% coverage")
        
        return masks, seg_vis, metadata
    
    def _threshold_segment(
        self,
        depth_map: np.ndarray,
        fg_thresh: float,
        mid_thresh: float
    ) -> Dict:
        """Simple depth-threshold segmentation."""
        fg_mask = ((depth_map >= fg_thresh) * 255).astype(np.uint8)
        mid_mask = (((depth_map >= mid_thresh) & (depth_map < fg_thresh)) * 255).astype(np.uint8)
        bg_mask = ((depth_map < mid_thresh) * 255).astype(np.uint8)
        
        return {
            "foreground": fg_mask,
            "midground": mid_mask,
            "background": bg_mask
        }
    
    def _kmeans_segment(
        self,
        depth_map: np.ndarray,
        img_bgr: np.ndarray,
        k: int = 3
    ) -> Dict:
        """
        K-Means clustering on depth + LAB color features.
        
        Clusters are sorted by mean depth to assign fg/mid/bg labels.
        """
        h, w = depth_map.shape
        
        # Convert to LAB color space (perceptually uniform)
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
        
        # Stack depth + color features (H*W, 4)
        # Weight depth more heavily (3x) than color
        d = depth_map.reshape(-1, 1)
        c = img_lab.reshape(-1, 3)
        features = np.concatenate([d * 3.0, c], axis=1).astype(np.float32)
        
        # Run K-Means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, labels, centers = cv2.kmeans(
            features, k, None, criteria,
            attempts=5, flags=cv2.KMEANS_PP_CENTERS
        )
        labels = labels.reshape(h, w)
        
        # Sort clusters by mean depth (ascending: bg, mid, fg)
        mean_depths = [depth_map[labels == i].mean() for i in range(k)]
        sorted_ids = np.argsort(mean_depths)
        
        bg_label = sorted_ids[0]
        mid_label = sorted_ids[1]
        fg_label = sorted_ids[2]
        
        masks = {
            "foreground": ((labels == fg_label) * 255).astype(np.uint8),
            "midground": ((labels == mid_label) * 255).astype(np.uint8),
            "background": ((labels == bg_label) * 255).astype(np.uint8)
        }
        
        return masks
    
    def _grabcut_segment(
        self,
        depth_map: np.ndarray,
        img_bgr: np.ndarray,
        fg_thresh: float,
        mid_thresh: float
    ) -> Dict:
        """
        GrabCut-based segmentation with automatic initialization from depth.
        
        Uses depth extremes to initialize foreground/background regions,
        then runs iterative graph-cut optimization.
        """
        h, w = depth_map.shape
        
        # Initialize GrabCut mask
        # 0: definite background, 1: definite foreground
        # 2: probable background, 3: probable foreground
        gc_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Use depth to initialize regions
        # Definite foreground: depth > fg_thresh + 0.1
        # Definite background: depth < mid_thresh - 0.1
        # Probable regions: in between
        gc_mask[depth_map > fg_thresh + 0.1] = cv2.GC_FGD  # Definite FG
        gc_mask[depth_map < mid_thresh - 0.1] = cv2.GC_BGD  # Definite BG
        gc_mask[(depth_map >= mid_thresh - 0.1) & (depth_map <= fg_thresh + 0.1)] = cv2.GC_PR_FGD
        
        # Run GrabCut
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        
        try:
            cv2.grabCut(
                img_bgr, gc_mask, None,
                bgd_model, fgd_model,
                iterCount=5,
                mode=cv2.GC_INIT_WITH_MASK
            )
        except Exception as e:
            print(f"   Warning: GrabCut failed ({str(e)}), falling back to threshold")
            return self._threshold_segment(depth_map, fg_thresh, mid_thresh)
        
        # Extract foreground and background
        fg_mask = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
        bg_mask = ((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)).astype(np.uint8) * 255
        
        # Create midground from depth thresholding
        mid_mask = (((depth_map >= mid_thresh) & (depth_map < fg_thresh)) * 255).astype(np.uint8)
        
        # Ensure masks don't overlap
        mid_mask = cv2.bitwise_and(mid_mask, cv2.bitwise_not(fg_mask))
        bg_mask = cv2.bitwise_and(bg_mask, cv2.bitwise_not(cv2.bitwise_or(fg_mask, mid_mask)))
        
        return {
            "foreground": fg_mask,
            "midground": mid_mask,
            "background": bg_mask
        }
    
    def _morphological_clean(
        self,
        masks: Dict,
        min_region_size: int
    ) -> Dict:
        """
        Remove small isolated regions and fill small holes.
        
        Uses morphological operations and connected component analysis.
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        cleaned = {}
        
        for name, mask in masks.items():
            # Morphological opening (remove small noise)
            m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Morphological closing (fill small holes)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
            
            # Remove small connected components
            if min_region_size > 0:
                m = self._remove_small_regions(m, min_region_size)
            
            cleaned[name] = m
        
        return cleaned
    
    def _remove_small_regions(
        self,
        mask: np.ndarray,
        min_size: int
    ) -> np.ndarray:
        """Remove connected components smaller than min_size pixels."""
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        
        # Create output mask
        output = np.zeros_like(mask)
        
        # Keep only large components (skip label 0 = background)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_size:
                output[labels == i] = 255
        
        return output
    
    def _edge_aware_refine(
        self,
        masks: Dict,
        img_bgr: np.ndarray
    ) -> Dict:
        """
        Apply edge-aware refinement to align mask boundaries with image edges.
        
        Uses guided filtering with the original image as guidance.
        Falls back to bilateral filtering if guided filter is not available.
        """
        # Convert to grayscale for guidance
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        refined = {}
        for name, mask in masks.items():
            mask_float = mask.astype(np.float32) / 255.0
            
            # Try guided filter first (requires opencv-contrib)
            try:
                refined_float = cv2.ximgproc.guidedFilter(
                    gray, mask_float, radius=8, eps=0.01
                )
            except AttributeError:
                # Fallback to bilateral filter if guided filter not available
                mask_uint8 = (mask_float * 255).astype(np.uint8)
                refined_uint8 = cv2.bilateralFilter(mask_uint8, 9, 75, 75)
                refined_float = refined_uint8.astype(np.float32) / 255.0
            
            refined_mask = (refined_float * 255).astype(np.uint8)
            refined[name] = refined_mask
        
        return refined
    
    def _apply_feathering(
        self,
        masks: Dict,
        feather_radius: int
    ) -> Dict:
        """
        Apply Gaussian blur to mask boundaries for smooth transitions.
        
        Creates soft alpha channels for better compositing.
        """
        if feather_radius < 2:
            return masks
        
        feathered = {}
        ksize = feather_radius * 2 + 1  # Ensure odd kernel size
        
        for name, mask in masks.items():
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(mask, (ksize, ksize), feather_radius / 3.0)
            feathered[name] = blurred
        
        return feathered
    
    def _make_visualization(
        self,
        masks: Dict,
        img_bgr: np.ndarray
    ) -> np.ndarray:
        """
        Create false-color visualization overlay.
        
        Colors: foreground=red, midground=green, background=blue
        """
        vis = np.zeros_like(img_bgr)
        
        # Apply colors (BGR format)
        vis[masks["background"] > 128] = (180, 80, 80)   # Bluish
        vis[masks["midground"] > 128] = (80, 180, 80)    # Greenish
        vis[masks["foreground"] > 128] = (80, 80, 220)   # Reddish
        
        # Blend with original for context
        vis = cv2.addWeighted(img_bgr, 0.45, vis, 0.55, 0)
        
        return vis
    
    def _compute_quality_metrics(
        self,
        masks: Dict,
        depth_map: np.ndarray,
        img_bgr: np.ndarray
    ) -> Dict:
        """
        Compute segmentation quality metrics.
        
        Metrics:
        - Boundary sharpness: Edge gradient magnitude at boundaries
        - Region coherence: Intra-region variance
        - Coverage balance: Distribution across layers
        """
        h, w = depth_map.shape
        total_pixels = h * w
        
        # Coverage percentages
        fg_pct = (masks["foreground"] > 128).sum() / total_pixels
        mid_pct = (masks["midground"] > 128).sum() / total_pixels
        bg_pct = (masks["background"] > 128).sum() / total_pixels
        
        # Coverage balance (penalize extreme imbalances)
        # Ideal: ~33% each, std=0. Worst: 100% one layer, std=47.1
        balance = 1.0 - (np.std([fg_pct, mid_pct, bg_pct]) / 0.471)
        balance = max(0.0, min(1.0, balance))
        
        # Boundary sharpness (average gradient at boundaries)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gradients = cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3)
        gradient_mag = np.abs(gradients)
        
        # Find boundaries
        fg_boundary = cv2.dilate(masks["foreground"], np.ones((3, 3))) - \
                     cv2.erode(masks["foreground"], np.ones((3, 3)))
        boundary_pixels = fg_boundary > 0
        
        if boundary_pixels.sum() > 0:
            sharpness = gradient_mag[boundary_pixels].mean() / 255.0
        else:
            sharpness = 0.5
        
        # Region coherence (inverse of depth variance within regions)
        coherence_scores = []
        for name, mask in masks.items():
            region_pixels = mask > 128
            if region_pixels.sum() > 0:
                region_depth = depth_map[region_pixels]
                variance = np.var(region_depth)
                coherence = 1.0 - min(variance, 1.0)
                coherence_scores.append(coherence)
        
        coherence = np.mean(coherence_scores) if coherence_scores else 0.5
        
        # Overall quality score
        overall = (0.4 * sharpness + 0.3 * coherence + 0.3 * balance)
        
        return {
            "fg_coverage": float(fg_pct),
            "mid_coverage": float(mid_pct),
            "bg_coverage": float(bg_pct),
            "boundary_sharpness": float(sharpness),
            "region_coherence": float(coherence),
            "coverage_balance": float(balance),
            "overall_score": float(overall)
        }


# ── Backward Compatibility Function ──────────────────────────────────

def segment_layers(
    depth_map: np.ndarray,
    img_bgr: np.ndarray = None,
    method: str = "threshold"
) -> Tuple:
    """
    Legacy function for backward compatibility.
    
    Uses default intelligent segmentation settings.
    """
    if img_bgr is None:
        # Create dummy image if not provided
        img_bgr = np.ones((*depth_map.shape, 3), dtype=np.uint8) * 128
    
    segmenter = IntelligentSegmenter()
    masks, seg_vis, metadata = segmenter.segment_layers(
        depth_map,
        img_bgr,
        method=method,
        fg_threshold=FG_THRESH,
        mid_threshold=MID_THRESH,
        feather_radius=FEATHER_RADIUS,
        min_region_size=MIN_REGION_SIZE,
        edge_refine=False  # Disable for backward compatibility
    )
    
    return masks, seg_vis
