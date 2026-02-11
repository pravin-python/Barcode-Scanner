"""
Validation and format filtering for barcode results.
Supports GTIN checksum validation and format filtering.
"""
from typing import List, Dict, Any, Optional


# 1D barcode formats that use GTIN checksum
GTIN_FORMATS = {'EAN13', 'EAN8', 'EAN-13', 'EAN-8', 'UPC_A', 'UPC_E', 'UPCA', 'UPCE'}

# Format name normalization
FORMAT_ALIASES = {
    'EAN-13': 'EAN13',
    'EAN-8': 'EAN8',
    'UPCA': 'UPC_A',
    'UPCE': 'UPC_E',
    'QR_CODE': 'QRCODE',
}


def normalize_format(fmt: str) -> str:
    """Normalize format name to standard form."""
    if fmt is None:
        return 'UNKNOWN'
    fmt_upper = str(fmt).upper().replace(' ', '_')
    return FORMAT_ALIASES.get(fmt_upper, fmt_upper)


def is_valid_gtin(text: str) -> bool:
    """
    Validate GTIN (EAN/UPC) checksum.
    Works for EAN-13, EAN-8, UPC-A, UPC-E (when expanded).
    """
    if not text or not text.isdigit():
        return False
        
    # Pad to even length for calculation
    if len(text) not in [8, 12, 13, 14]:
        return False
        
    digits = [int(d) for d in text]
    
    # GTIN checksum: sum of odd positions * 1 + even positions * 3 (from right)
    # Must be divisible by 10
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i == 0:
            # This is the check digit
            check_digit = d
        elif i % 2 == 1:
            total += d
        else:
            total += d * 3
            
    calculated_check = (10 - (total % 10)) % 10
    return calculated_check == check_digit


def validate_result(result: Dict[str, Any], formats: Optional[List[str]] = None) -> bool:
    """
    Validate a single barcode result.
    
    Args:
        result: Decode result dict with 'text' and 'format'
        formats: Optional list of allowed formats
        
    Returns:
        True if valid, False otherwise
    """
    text = result.get('text', '')
    fmt = normalize_format(result.get('format', ''))
    
    # Empty text is invalid
    if not text or len(text) == 0:
        return False
        
    # Format filter
    if formats:
        normalized_formats = {normalize_format(f) for f in formats}
        if fmt not in normalized_formats:
            return False
            
    # GTIN checksum validation
    if fmt in GTIN_FORMATS or normalize_format(fmt) in GTIN_FORMATS:
        if not is_valid_gtin(text):
            return False
            
    return True


def filter_results(
    results: List[Dict[str, Any]],
    formats: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    Filter and validate barcode results.
    
    Args:
        results: List of decode results
        formats: Optional list of allowed formats
        
    Returns:
        Filtered list of valid results
    """
    if not results:
        return []
        
    valid = []
    for result in results:
        # Normalize format in result
        if 'format' in result:
            result['format'] = normalize_format(result['format'])
            
        if validate_result(result, formats):
            valid.append(result)
            
    return valid


def deduplicate_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate results based on text+format."""
    seen = set()
    unique = []
    
    for result in results:
        key = f"{result.get('text', '')}_{result.get('format', '')}"
        if key not in seen:
            seen.add(key)
            unique.append(result)
            
    return unique
