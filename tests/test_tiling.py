"""Tests for tile generation functionality."""
import numpy as np
import pytest
from app.pipeline.tiling import generate_tiles, map_roi_to_original


def test_tile_count_2x2():
    """Test that 2x2 grid generates approximately 4 tiles."""
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    tiles = generate_tiles(img, grids=[2], overlap=0.1, max_tiles=20)
    # 2x2 = 4 tiles
    assert len(tiles) >= 4


def test_tile_count_3x3():
    """Test that 3x3 grid generates approximately 9 tiles."""
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    tiles = generate_tiles(img, grids=[3], overlap=0.1, max_tiles=20)
    # 3x3 = 9 tiles
    assert len(tiles) >= 9


def test_tile_max_cap():
    """Test that max_tiles cap is respected."""
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    tiles = generate_tiles(img, grids=[2, 3], overlap=0.1, max_tiles=5)
    assert len(tiles) <= 5


def test_tile_coords_valid():
    """Test that tile coordinates are valid."""
    img = np.zeros((800, 600, 3), dtype=np.uint8)
    tiles = generate_tiles(img, grids=[2], overlap=0.1, max_tiles=10)
    
    for tile_img, coords, idx in tiles:
        x1, y1, x2, y2 = coords
        assert x1 >= 0
        assert y1 >= 0
        assert x2 <= 600
        assert y2 <= 800
        assert x2 > x1
        assert y2 > y1
        assert tile_img.shape[0] == (y2 - y1)
        assert tile_img.shape[1] == (x2 - x1)


def test_small_image_no_tiles():
    """Test that small images return no tiles."""
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    tiles = generate_tiles(img, grids=[2], overlap=0.1, max_tiles=10)
    assert len(tiles) == 0


def test_map_roi_to_original():
    """Test coordinate mapping from tile to original."""
    roi_in_tile = [10, 20, 50, 60]
    tile_coords = [100, 200, 300, 400]
    
    mapped = map_roi_to_original(roi_in_tile, tile_coords)
    
    assert mapped == [110, 220, 150, 260]
