import cv2
import numpy as np
import pytest
from app.pipeline.roi_classical import get_1d_barcode_rois
from app.utils.image import generate_tiles
from app.core.config import settings

def create_synthetic_barcode(width=200, height=80, num_bars=20):
    img = np.full((height, width), 255, dtype=np.uint8)
    # Draw random bars
    bar_w = width // (num_bars * 2)
    for i in range(num_bars):
        x = i * 2 * bar_w + 10
        cv2.rectangle(img, (x, 10), (x + bar_w, height - 10), 0, -1)
    return img

def test_roi_classical_detection():
    # Create a blank image and put a barcode in it
    canvas = np.full((600, 800), 255, dtype=np.uint8)
    barcode = create_synthetic_barcode(150, 50)
    
    # Place at 200, 200
    x, y = 200, 200
    h, w = barcode.shape
    canvas[y:y+h, x:x+w] = barcode
    
    # Run detector
    rois = get_1d_barcode_rois(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR))
    
    assert len(rois) > 0
    # Check if any roi covers the barcode area relatively well
    found = False
    for r in rois:
        rx1, ry1, rx2, ry2, score = r
        # Intersection over Union or simple containment check
        # Barcode center
        cx, cy = x + w/2, y + h/2
        if rx1 < cx < rx2 and ry1 < cy < ry2:
            found = True
            break
            
    assert found, "Classical ROI finder failed to detect synthetic barcode"

def test_tile_generation():
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    tiles = generate_tiles(img, grid_size=2, overlap=0.1)
    
    # Should get approx 4 tiles (2x2), maybe more depending on overlap step logic
    # With strict 2x2 grid logic, it's 4.
    assert len(tiles) >= 4
    
    # Check dimensions
    t1, coords = tiles[0]
    expected_dim = 1000 // 2
    assert t1.shape[0] >= expected_dim
    assert t1.shape[1] >= expected_dim

def test_config_defaults():
    # Verify strict small barcode limits
    assert settings.TIME_BUDGET_MS >= 60
    assert settings.MAX_TILES >= 9
    assert 2 in settings.UPSCALE_FACTORS
    assert 4 in settings.UPSCALE_FACTORS
