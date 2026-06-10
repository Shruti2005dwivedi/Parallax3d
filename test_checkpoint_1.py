"""
Checkpoint 1: Verify Enhanced Preprocessing and Depth Estimation
"""

import cv2
import numpy as np
import sys
import os

# Add parallax_3d to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'parallax_3d'))

from pipeline.enhanced_preprocessor import EnhancedPreprocessor
from pipeline.depth_estimator import AdvancedDepthEstimator

def test_enhanced_preprocessor():
    """Test enhanced preprocessor with sample image."""
    print("\n" + "="*60)
    print("Testing Enhanced Preprocessor")
    print("="*60)
    
    # Load sample image
    img_path = "assets/sample_synthetic.jpg"
    if not os.path.exists(img_path):
        print(f"❌ Sample image not found: {img_path}")
        return False
    
    img = cv2.imread(img_path)
    print(f"✓ Loaded image: {img.shape}")
    
    # Test with different methods
    preprocessor = EnhancedPreprocessor()
    
    # Test 1: Bilateral denoising + CLAHE
    print("\nTest 1: Bilateral + CLAHE")
    img_orig, img_proc, metadata = preprocessor.preprocess(
        img,
        denoise_method="bilateral",
        denoise_strength=0.5,
        contrast_method="clahe",
        sharpen_strength=0.0
    )
    print(f"✓ Output shape: {img_proc.shape}")
    print(f"✓ Noise level detected: {metadata['noise_level']:.1f}")
    print(f"✓ Metadata: {metadata}")
    
    # Test 2: NLM denoising + Adaptive Gamma
    print("\nTest 2: NLM + Adaptive Gamma")
    img_orig, img_proc, metadata = preprocessor.preprocess(
        img,
        denoise_method="nlm",
        denoise_strength=0.7,
        contrast_method="adaptive_gamma",
        sharpen_strength=0.5
    )
    print(f"✓ Output shape: {img_proc.shape}")
    print(f"✓ Sharpening applied: {metadata['sharpen_strength']}")
    
    # Test 3: Color correction
    print("\nTest 3: With Color Correction")
    img_orig, img_proc, metadata = preprocessor.preprocess(
        img,
        auto_color_correct=True
    )
    print(f"✓ Color corrected: {metadata['color_corrected']}")
    
    print("\n✅ Enhanced Preprocessor: ALL TESTS PASSED")
    return True


def test_advanced_depth_estimator():
    """Test advanced depth estimator with multiple models."""
    print("\n" + "="*60)
    print("Testing Advanced Depth Estimator")
    print("="*60)
    
    # Load sample image
    img_path = "assets/sample_synthetic.jpg"
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, (640, 384))
    
    # Test 1: MiDaS_small (fast)
    print("\nTest 1: MiDaS_small")
    estimator_small = AdvancedDepthEstimator(model_type="MiDaS_small")
    depth_map, metadata = estimator_small.estimate_depth(
        img_resized,
        refine_edges=True
    )
    print(f"✓ Depth map shape: {depth_map.shape}")
    print(f"✓ Depth range: [{depth_map.min():.3f}, {depth_map.max():.3f}]")
    print(f"✓ Inference time: {metadata['inference_time']:.2f}s")
    print(f"✓ Device: {metadata['device']}")
    print(f"✓ Edge refined: {metadata['edge_refined']}")
    
    # Test 2: Without edge refinement
    print("\nTest 2: Without Edge Refinement")
    depth_map_raw, metadata_raw = estimator_small.estimate_depth(
        img_resized,
        refine_edges=False
    )
    print(f"✓ Raw depth map shape: {depth_map_raw.shape}")
    print(f"✓ Edge refined: {metadata_raw['edge_refined']}")
    
    # Test 3: Model info
    print("\nTest 3: Model Information")
    for model_type in ["MiDaS_small", "DPT_Hybrid", "DPT_Large"]:
        info = AdvancedDepthEstimator.get_model_info(model_type)
        print(f"✓ {model_type}: {info['size_mb']}MB, {info['speed']}, {info['quality']} quality")
    
    print("\n✅ Advanced Depth Estimator: ALL TESTS PASSED")
    return True


def main():
    """Run all checkpoint tests."""
    print("\n" + "="*60)
    print("CHECKPOINT 1: Enhanced Preprocessing & Depth Estimation")
    print("="*60)
    
    try:
        # Test preprocessing
        if not test_enhanced_preprocessor():
            print("\n❌ CHECKPOINT FAILED: Enhanced Preprocessor")
            return False
        
        # Test depth estimation
        if not test_advanced_depth_estimator():
            print("\n❌ CHECKPOINT FAILED: Advanced Depth Estimator")
            return False
        
        print("\n" + "="*60)
        print("✅ CHECKPOINT 1 PASSED: All systems operational!")
        print("="*60)
        return True
        
    except Exception as e:
        print(f"\n❌ CHECKPOINT FAILED with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
