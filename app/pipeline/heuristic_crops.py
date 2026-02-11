"""
Heuristic crop generator for barcode scanning.
Generates candidate crops based on common barcode locations (bottom, sides, center).
"""
import numpy as np
from typing import List, Tuple, Dict

def generate_heuristic_crops(image: np.ndarray) -> List[Tuple[np.ndarray, str, List[int]]]:
    """
    Generate heuristic crops.
    Returns list of (crop_image, crop_tag, [x1, y1, x2, y2]).
    """
    h, w = image.shape[:2]
    crops = []
    
    # 1. Full Image (implicit, typically handled by caller, but good for completeness)
    # crops.append((image, "full", [0, 0, w, h]))
    
    # 2. Bottom Bands (common for packaging)
    # Define bottom percentages
    bottom_percents = [0.3, 0.4, 0.5, 0.6] 
    
    for p in bottom_percents:
        y_start = int(h * (1.0 - p))
        if y_start < 0: y_start = 0
        crop = image[y_start:h, 0:w]
        crops.append((crop, f"bottom_{int(p*100)}", [0, y_start, w, h]))

    # 3. Quadrants (Bottom-Left, Bottom-Right) - often used for codes
    # 70% width x 50% height
    quad_h = int(h * 0.5)
    quad_w = int(w * 0.7)
    
    # Bottom Left
    y_start = h - quad_h
    crop_bl = image[y_start:h, 0:quad_w]
    crops.append((crop_bl, "bottom_left_quad", [0, y_start, quad_w, h]))
    
    # Bottom Right
    x_start = w - quad_w
    crop_br = image[y_start:h, x_start:w]
    crops.append((crop_br, "bottom_right_quad", [x_start, y_start, w, h]))

    # 4. Vertical Bands (Left/Right) - for side labels
    band_w = int(w * 0.25)
    
    # Left Band
    crop_l = image[0:h, 0:band_w]
    crops.append((crop_l, "left_band_25", [0, 0, band_w, h]))
    
    # Right Band
    x_start = w - band_w
    crop_r = image[0:h, x_start:w]
    crops.append((crop_r, "right_band_25", [x_start, 0, w, h]))
    
    # 5. Center Crop (focus on main content)
    # 60% center
    cx, cy = w // 2, h // 2
    cw, ch = int(w * 0.6), int(h * 0.6)
    x1 = max(0, cx - cw // 2)
    y1 = max(0, cy - ch // 2)
    x2 = min(w, x1 + cw)
    y2 = min(h, y1 + ch)
    
    crop_c = image[y1:y2, x1:x2]
    crops.append((crop_c, "center_60", [x1, y1, x2, y2]))
    
    return crops

def map_crop_roi_to_original(crop_roi: List[int], crop_coords: List[int]) -> List[int]:
    """
    Map coordinates found inside a crop back to original image coordinates.
    crop_roi: [x1, y1, x2, y2] inside the crop
    crop_coords: [crop_x1, crop_y1, crop_x2, crop_y2] of the crop in original image
    """
    cx1, cy1, _, _ = crop_coords
    rx1, ry1, rx2, ry2 = crop_roi
    
    return [rx1 + cx1, ry1 + cy1, rx2 + cx1, ry2 + cy1]
