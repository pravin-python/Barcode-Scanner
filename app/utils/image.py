import cv2
import numpy as np
from fastapi import HTTPException
from app.core.logger import logger

def decode_image_bytes(image_data: bytes) -> np.ndarray:
    """
    Convert raw bytes to OpenCV BGR image.
    """
    try:
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Could not decode image bytes")
            
        return img
    except Exception as e:
        logger.error(f"Image decode error: {e}")
        raise HTTPException(status_code=400, detail="Invalid image data")

def crop_roi(image: np.ndarray, roi: list) -> np.ndarray:
    """
    Crop image based on ROI [x1, y1, x2, y2].
    """
    x1, y1, x2, y2 = map(int, roi)
    h, w = image.shape[:2]
    
    # Clamp to image bounds
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return image # Return original if invalid crop
        
    return image[y1:y2, x1:x2]

def generate_tiles(image: np.ndarray, grid_size: int = 3, overlap: float = 0.1) -> list:
    """
    Split image into a grid of tiles with overlap.
    Returns list of (tile_img, [x, y, w, h]) tuples.
    """
    tiles = []
    h, w = image.shape[:2]
    
    # If image is too small, don't tile
    if w < 200 or h < 200:
        return []

    # Calculate tile size
    # We want grid_size x grid_size tiles
    # Effective step size is size * (1-overlap)
    
    # Simplified approach: fixed number of splits
    # Just do a sliding window style or simple grid?
    # Simple grid:
    
    tile_h = int(h / grid_size)
    tile_w = int(w / grid_size)
    
    step_h = int(tile_h * (1 - overlap))
    step_w = int(tile_w * (1 - overlap))
    
    # Ensure minimum tile size
    if tile_h < 50 or tile_w < 50:
         return []

    for y in range(0, h, step_h):
        for x in range(0, w, step_w):
            # Crop coords
            x1 = x
            y1 = y
            x2 = min(x + tile_w, w)
            y2 = min(y + tile_h, h)
            
            # If we are at the edge and tile is too small, extend back or skip
            # Let's just crop. If it's too small (<50% of tile w), skip
            curr_w = x2 - x1
            curr_h = y2 - y1
            
            if curr_w < 20 or curr_h < 20: continue
            
            tile = image[y1:y2, x1:x2]
            tiles.append((tile, [x1, y1, x2, y2]))
            
            if x2 >= w: break
        if y2 >= h: break
        
    return tiles
