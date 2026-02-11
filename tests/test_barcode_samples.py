"""
Tests for barcode scanning with sample images.
Expected barcode text: 8901786670079 (EAN-13)
"""
import pytest
import cv2
import numpy as np
import os

# Import the test utilities
from app.pipeline.decode import Decoder
from app.pipeline.variants import generate_variants
from app.pipeline.multiscale import generate_scaled_images, get_optimal_scales_for_size
from app.pipeline.validate import is_valid_gtin, filter_results


EXPECTED_BARCODE = "8901786670079"
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")


def create_synthetic_barcode_image():
    """Create a synthetic EAN-13 barcode-like image for testing."""
    # Create a white background
    img = np.ones((100, 200), dtype=np.uint8) * 255
    
    # Draw black bars (simplified pattern)
    bar_positions = [10, 15, 25, 30, 35, 45, 50, 55, 65, 70, 80, 85, 90, 100, 105, 110, 120, 125, 135, 140, 145, 155, 160, 165, 175, 180, 185]
    for pos in bar_positions:
        if pos < 195:
            img[10:90, pos:pos+3] = 0
            
    return img


class TestMultiscale:
    """Test multi-scale image generation."""
    
    def test_generate_scaled_images_includes_downscale(self):
        """Verify that downscale factors (0.5, 0.75) are included."""
        img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        
        scales = [0.5, 0.75, 1.0, 1.5, 2.0]
        scaled_images = generate_scaled_images(img, scales=scales)
        
        # Check that downscales are present
        generated_scales = [s for _, s in scaled_images]
        assert 0.5 in generated_scales, "0.5x scale missing (critical for some barcodes)"
        assert 0.75 in generated_scales, "0.75x scale missing"
        
    def test_get_optimal_scales_large_image(self):
        """Large images should prioritize downscale."""
        scales = get_optimal_scales_for_size(2000, 1500)
        assert 0.5 in scales or 0.25 in scales, "Large images should have downscale options"
        
    def test_get_optimal_scales_small_image(self):
        """Small images should prioritize upscale."""
        scales = get_optimal_scales_for_size(100, 80)
        assert any(s > 1.0 for s in scales), "Small images should have upscale options"


class TestValidation:
    """Test GTIN validation."""
    
    def test_valid_ean13(self):
        """Test valid EAN-13 checksum."""
        assert is_valid_gtin(EXPECTED_BARCODE) == True, f"{EXPECTED_BARCODE} should be valid"
        
    def test_valid_ean13_examples(self):
        """Test known valid EAN-13 codes."""
        valid_codes = [
            "5901234123457",
            "4006381333931",
            "0012345678905",
        ]
        for code in valid_codes:
            assert is_valid_gtin(code) == True, f"{code} should be valid"
            
    def test_invalid_ean13(self):
        """Test invalid EAN-13 checksums."""
        invalid_codes = [
            "5901234123458",  # Wrong check digit
            "8901786670078",  # Wrong check digit
            "ABC1234567890",  # Non-numeric
        ]
        for code in invalid_codes:
            assert is_valid_gtin(code) == False, f"{code} should be invalid"


class TestVariants:
    """Test preprocessing variants."""
    
    def test_variant_count(self):
        """Test that we generate expected number of variants."""
        img = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        variants = generate_variants(img, max_variants=8)
        
        assert len(variants) >= 6, "Should generate at least 6 variants"
        assert len(variants) <= 8, "Should respect max_variants"
        
    def test_variants_have_tags(self):
        """Test that all variants have tags."""
        img = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        variants = generate_variants(img, max_variants=6)
        
        for name, var_img in variants:
            assert name is not None and len(name) > 0, "Each variant should have a tag"
            assert var_img is not None, "Each variant should have an image"


class TestDecoder:
    """Test decoder engines."""
    
    def test_decoder_returns_structured_result(self):
        """Test that decoder returns properly structured results."""
        img = create_synthetic_barcode_image()
        
        # Try decoding - may or may not succeed
        results = Decoder.decode_all_engines(img)
        
        for result in results:
            assert 'text' in result, "Result should have 'text'"
            assert 'format' in result, "Result should have 'format'"
            assert 'engine' in result, "Result should have 'engine'"


class TestFilterResults:
    """Test result filtering."""
    
    def test_filter_by_format(self):
        """Test format filtering works."""
        results = [
            {'text': '1234567890123', 'format': 'EAN13', 'engine': 'zxing'},
            {'text': 'QRDATA', 'format': 'QRCODE', 'engine': 'zxing'},
        ]
        
        filtered = filter_results(results, formats=['EAN13'])
        
        assert len(filtered) == 1
        assert filtered[0]['format'] == 'EAN13'
        
    def test_filter_validates_gtin(self):
        """Test that GTIN validation is applied."""
        results = [
            {'text': '5901234123457', 'format': 'EAN13', 'engine': 'zxing'},  # Valid
            {'text': '5901234123458', 'format': 'EAN13', 'engine': 'zxing'},  # Invalid checksum
        ]
        
        filtered = filter_results(results, formats=None)
        
        assert len(filtered) == 1, "Only valid GTIN should pass"
        assert filtered[0]['text'] == '5901234123457'


# Placeholder for file-based tests
# When actual test images are placed in tests/assets/, uncomment these:

# class TestSampleImages:
#     """Test with actual sample images."""
#     
#     @pytest.fixture
#     def sample_image_1(self):
#         path = os.path.join(ASSETS_DIR, "sample1.jpg")
#         if os.path.exists(path):
#             return cv2.imread(path)
#         return None
#     
#     def test_sample1_decodes_expected_barcode(self, sample_image_1):
#         if sample_image_1 is None:
#             pytest.skip("Sample image not found")
#             
#         # Try multiscale decode
#         for scaled_img, scale in generate_scaled_images(sample_image_1):
#             results = Decoder.decode_all_engines(scaled_img)
#             for r in results:
#                 if r['text'] == EXPECTED_BARCODE:
#                     return  # Success!
#                     
#         pytest.fail(f"Expected barcode {EXPECTED_BARCODE} not found")
