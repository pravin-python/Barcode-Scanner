"""
Tiling generator for splitting image into grids.
Supports overlap and multiple grid sizes.
"""
import numpy as np
from typing import List, Tuple

def generate_tiles(
    image: np.ndarray, 
    grids: List[int] = None, 
    overlap: float = 0.15,
    max_tiles: int = 16
) -> List[Tuple[np.ndarray, List[int], int]]:
    """
    Generate image tiles.
    Returns list of (tile_image, [x1, y1, x2, y2], tile_index)
    """
    if grids is None:
        grids = [2, 3] # Default grids
        
    tiles = []
    h, w = image.shape[:2]
    tile_idx = 0
    
    for n in grids:
        # Check if we exceeded max tiles (approximate check)
        if len(tiles) >= max_tiles:
            break
            
        step_x = w / n
        step_y = h / n
        
        # Calculate overlap pixels
        ov_x = int(step_x * overlap)
        ov_y = int(step_y * overlap)
        
        step_x = int(step_x)
        step_y = int(step_y)
        
        for i in range(n):
            for j in range(n):
                if len(tiles) >= max_tiles:
                    break
                    
                x1 = max(0, i * step_x - ov_x)
                y1 = max(0, j * step_y - ov_y)
                x2 = min(w, (i + 1) * step_x + ov_x)
                y2 = min(h, (j + 1) * step_y + ov_y)
                
                # Ensure valid crop
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                tile = image[y1:y2, x1:x2]
                tiles.append((tile, [x1, y1, x2, y2], tile_idx))
                tile_idx += 1
                
    return tiles

def map_roi_to_original(roi: List[int], tile_coords: List[int]) -> List[int]:
    """Map ROI in tile coordinates to original image coordinates."""
    tx1, ty1, _, _ = tile_coords
    rx1, ry1, rx2, ry2 = roi
    return [rx1 + tx1, ry1 + ty1, rx2 + tx1, ry2 + ty1]
