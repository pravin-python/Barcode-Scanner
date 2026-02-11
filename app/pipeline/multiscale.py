"""
Multi-scale image generator with progressive widening strategy.
CRITICAL: Includes both downscale (for large images) and upscale (for small barcodes).
"""
import cv2
import numpy as np
from typing import List, Tuple, Set

# Scale sets for progressive widening
BASE_SCALES_FAST = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
EXTRA_SCALES_MED = [0.33, 0.4, 0.6, 0.9, 1.75, 2.5, 3.0]
EXTRA_SCALES_EXHAUSTIVE = [
    0.2, 0.25, 0.28, 0.3, 0.45, 0.55, 0.65, 0.85,
    1.1, 1.35, 1.6, 2.25, 2.75, 3.5, 4.0, 5.0, 6.0, 8.0
]


def deduplicate_scales(scales: List[float], tolerance: float = 0.05) -> List[float]:
    """Remove scales that are too close to each other."""
    if not scales:
        return []
    
    scales = sorted(set(scales))
    unique = [scales[0]]
    
    for scale in scales[1:]:
        if abs(scale - unique[-1]) > tolerance:
            unique.append(scale)
    
    return unique


def get_scales_for_mode(exhaustive: bool = False, medium: bool = False) -> List[float]:
    """
    Get scale factors based on search mode.
    
    Args:
        exhaustive: If True, use maximum scale set
        medium: If True, use medium scale set
        
    Returns:
        Deduplicated list of scale factors
    """
    if exhaustive:
        scales = BASE_SCALES_FAST + EXTRA_SCALES_MED + EXTRA_SCALES_EXHAUSTIVE
    elif medium:
        scales = BASE_SCALES_FAST + EXTRA_SCALES_MED
    else:
        scales = BASE_SCALES_FAST
    
    return deduplicate_scales(scales)


def generate_scaled_images(
    image: np.ndarray,
    scales: List[float] = None,
    min_dimension: int = 30,
    max_dimension: int = 8000
) -> List[Tuple[np.ndarray, float]]:
    """
    Generate scaled versions of an image.
    
    Args:
        image: Input image (BGR or grayscale)
        scales: List of scale factors. If None, uses BASE_SCALES_FAST
        min_dimension: Skip if result would be smaller
        max_dimension: Skip if result would be larger
        
    Returns:
        List of (scaled_image, scale_factor) tuples
    """
    if scales is None:
        scales = BASE_SCALES_FAST
    
    scales = deduplicate_scales(scales)
    h, w = image.shape[:2]
    results = []
    
    for scale in scales:
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Skip if too small or too large
        if new_w < min_dimension or new_h < min_dimension:
            continue
        if new_w > max_dimension or new_h > max_dimension:
            continue
        
        # Choose interpolation method
        if scale < 1.0:
            # Downscale - use INTER_AREA for less aliasing
            interp = cv2.INTER_AREA
        elif scale == 1.0:
            results.append((image.copy(), 1.0))
            continue
        else:
            # Upscale - use LANCZOS4 for quality
            interp = cv2.INTER_LANCZOS4
        
        try:
            scaled = cv2.resize(image, (new_w, new_h), interpolation=interp)
            results.append((scaled, scale))
        except Exception:
            continue
    
    return results


def get_adaptive_scales(w: int, h: int, exhaustive: bool = False) -> List[float]:
    """
    Return appropriate scales based on image dimensions.
    Small images need upscale, large images need downscale.
    """
    min_dim = min(w, h)
    max_dim = max(w, h)
    
    base_scales = []
    
    if min_dim < 100:
        # Very small - focus on upscale
        base_scales = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    elif min_dim < 300:
        # Small - upscale more
        base_scales = [0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    elif min_dim < 600:
        # Medium - balanced
        base_scales = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
    elif min_dim < 1200:
        # Large - focus on downscale
        base_scales = [0.33, 0.5, 0.75, 1.0, 1.25, 1.5]
    else:
        # Very large - aggressive downscale
        base_scales = [0.2, 0.33, 0.5, 0.75, 1.0]
    
    if exhaustive:
        # Add intermediate scales
        extra = [0.4, 0.6, 0.9, 1.1, 1.75, 2.25, 3.5, 5.0]
        base_scales.extend(extra)
    
    return deduplicate_scales(base_scales)
