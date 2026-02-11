"""Tests for format filtering functionality."""
import pytest
from app.pipeline.validate import filter_results, is_valid_gtin


def test_filter_by_format():
    """Test filtering results by allowed formats."""
    results = [
        {'text': '1234567890123', 'format': 'EAN13', 'engine': 'zxing'},
        {'text': 'QRDATA', 'format': 'QR_CODE', 'engine': 'zxing'},
        {'text': '12345678', 'format': 'EAN8', 'engine': 'pyzbar'},
    ]
    
    filtered = filter_results(results, formats=['EAN13', 'EAN8'])
    
    assert len(filtered) == 2
    assert all(r['format'] in ['EAN13', 'EAN8'] for r in filtered)


def test_filter_no_formats():
    """Test that None formats returns all results."""
    results = [
        {'text': '1234567890123', 'format': 'EAN13', 'engine': 'zxing'},
        {'text': 'QRDATA', 'format': 'QR_CODE', 'engine': 'zxing'},
    ]
    
    filtered = filter_results(results, formats=None)
    
    assert len(filtered) == 2


def test_filter_empty_formats():
    """Test that empty formats list returns all results."""
    results = [
        {'text': '1234567890123', 'format': 'EAN13', 'engine': 'zxing'},
    ]
    
    filtered = filter_results(results, formats=[])
    
    assert len(filtered) == 1


def test_gtin_validation_valid():
    """Test GTIN validation with valid checksum."""
    # Valid EAN-13 with correct checksum
    assert is_valid_gtin('5901234123457') == True


def test_gtin_validation_invalid():
    """Test GTIN validation with invalid checksum."""
    # Invalid checksum
    assert is_valid_gtin('5901234123458') == False


def test_gtin_validation_non_numeric():
    """Test GTIN validation with non-numeric input."""
    assert is_valid_gtin('ABC12345') == False
