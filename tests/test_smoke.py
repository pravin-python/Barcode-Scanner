"""
Tests for baseline functionality (Smoke Tests).
Must run without network.
"""
import pytest
import numpy as np
import cv2
import os
from app.pipeline.decode import Decoder, decode_opencv
from app.pipeline.orchestrator import ScanOrchestrator

# Create dummy asset for test if missing
ASSET_DIR = "tests/assets"
os.makedirs(ASSET_DIR, exist_ok=True)
SAMPLE_PATH = os.path.join(ASSET_DIR, "sample_barcode.png")

def create_sample_barcode():
    # Only create if needed (requires cv2 barcode encoder or manual drawing)
    # Since we can't reliably generate a valid barcode without a lib, 
    # we will rely on checking if the user provided one or mock the decoder.
    # For now, we mock the decoder return to test pipeline flow.
    pass

@pytest.mark.asyncio
async def test_orchestrator_flow():
    """Test that orchestrator runs stages and returns attempts."""
    # Create a dummy image
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    # Draw white background
    img.fill(255)
    # Draw "fake" barcode pattern (black bars)
    for i in range(10, 190, 10):
        cv2.line(img, (i, 20), (i, 80), (0, 0, 0), 2)
        
    orch = ScanOrchestrator(time_budget_ms=500, exhaustive=False)
    results = await orch.scan(img)
    
    # Even if no barcode found, stats should be populated
    assert orch.stats['total_attempts'] > 0
    assert orch.stats['stage0'] > 0
    assert orch.attempt_log is not None

def test_opencv_decoder_direct():
    """Test direct call to OpenCV decoder."""
    # If OpenCV version supports it, this shouldn't crash
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    status = Decoder.get_status()
    if status['opencv']:
        res = decode_opencv(img)
        assert isinstance(res, list)

def test_engine_status():
    """Test that safe engine status is returned."""
    status = Decoder.get_status()
    assert 'opencv' in status
    assert 'zxing' in status
    assert isinstance(status['opencv'], bool)
