"""Tests for perspective correction functionality."""
import cv2
import numpy as np
import pytest
from app.pipeline.perspective import correct_perspective, upscale_with_sharpen, order_points


def test_correct_perspective_with_crop():
    """Test perspective correction on a cropped region."""
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    # Draw a rectangle to simulate barcode
    cv2.rectangle(img, (50, 50), (250, 150), (255, 255, 255), -1)
    
    roi_box = [40, 40, 260, 160]
    results = correct_perspective(img, roi_box)
    
    assert len(results) >= 1  # At least the original crop


def test_correct_perspective_empty_roi():
    """Test that empty ROI returns empty results."""
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    roi_box = [100, 100, 50, 50]  # Invalid (x2 < x1)
    
    results = correct_perspective(img, roi_box)
    assert len(results) == 0


def test_upscale_with_sharpen():
    """Test upscaling with sharpening."""
    img = np.zeros((50, 100), dtype=np.uint8)
    
    upscaled = upscale_with_sharpen(img, factor=2, sharpen=True)
    
    assert upscaled.shape[0] == 100
    assert upscaled.shape[1] == 200


def test_upscale_factor_one():
    """Test that factor=1 returns original."""
    img = np.zeros((50, 100), dtype=np.uint8)
    
    result = upscale_with_sharpen(img, factor=1)
    
    assert result.shape == img.shape


def test_order_points():
    """Test point ordering for perspective transform."""
    # Random quadrilateral points
    pts = np.array([[10, 10], [90, 15], [85, 85], [5, 90]], dtype="float32")
    
    ordered = order_points(pts)
    
    # Should be ordered: top-left, top-right, bottom-right, bottom-left
    assert len(ordered) == 4
    # Top-left should have smallest sum
    assert ordered[0].sum() <= ordered[2].sum()
