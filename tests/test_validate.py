import pytest
from app.pipeline.validate import validate_checksum, calculate_checksum

def test_calculate_checksum_gtin13():
    # EAN-13 example: 8901234567890
    # Check digit is 0. 
    # Calculation: 
    # 890123456789 (without last digit)
    # Odd positions (from right): 9,7,5,3,1,9 -> 9+7+5+3+1+9 = 34 * 3 = 102
    # Even positions (from right): 8,6,4,2,0,8 -> 8+6+4+2+0+8 = 28 * 1 = 28
    # Total = 130. Nearest 10 is 130. 130-130 = 0.
    
    # Wait, simple Python check:
    # 978020137962 + check digit ?
    # 978-0-201-37962-4 (ISBN-13)
    assert calculate_checksum("978020137962") == 4
    
def test_validate_ean13_correct():
    # Valid EAN-13
    assert validate_checksum("9780201379624", "EAN13") == True

def test_validate_ean13_incorrect():
    # Invalid Checksum (last digit changed to 5)
    assert validate_checksum("9780201379625", "EAN13") == False

def test_validate_upca_correct():
    # Valid UPC-A: 036000291452
    assert validate_checksum("036000291452", "UPCA") == True

def test_validate_non_numeric():
    # Alphanumeric format QR shouldn't run checksum logic
    assert validate_checksum("https://google.com", "QR_CODE") == True
    
    # But if we force EAN13 on non-numeric, it should fail
    assert validate_checksum("ABC", "EAN13") == False
