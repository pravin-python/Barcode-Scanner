"""
OpenCV BarcodeDetector engine.
Uses cv2.barcode.BarcodeDetector for 1D barcode detection and decoding.
"""
import cv2
import numpy as np
from typing import List, Dict, Any

# Check if OpenCV BarcodeDetector is available
OPENCV_BARCODE_AVAILABLE = False
_detector = None

try:
    # OpenCV 4.5.3+ has barcode module
    _detector = cv2.barcode.BarcodeDetector()
    OPENCV_BARCODE_AVAILABLE = True
except AttributeError:
    pass
except Exception:
    pass


def decode_opencv(image: np.ndarray) -> List[Dict[str, Any]]:
    """
    Decode barcode using OpenCV BarcodeDetector.
    
    Args:
        image: Input image (BGR or grayscale)
        
    Returns:
        List of {text, format, engine} dicts
    """
    if not OPENCV_BARCODE_AVAILABLE or _detector is None:
        return []
        
    results = []
    
    try:
        # Ensure BGR format
        if len(image.shape) == 2:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = image
            
        # detectAndDecode returns different values in different OpenCV versions
        # Some return: (retval, decoded_info, decoded_type, points)
        # Some return: (decoded_info, decoded_type, points)
        try:
            retval = _detector.detectAndDecode(img_bgr)
            
            if len(retval) == 4:
                # Newer API: (retval, decoded_info, decoded_type, points)
                ok, decoded_info, decoded_type, points = retval
            elif len(retval) == 3:
                # Older API: (decoded_info, decoded_type, points)
                decoded_info, decoded_type, points = retval
                ok = True
            else:
                return []
                
            if decoded_info is None:
                return []
                
            # decoded_info and decoded_type can be tuples
            if isinstance(decoded_info, (list, tuple)):
                for i, text in enumerate(decoded_info):
                    if text and len(text) > 0:
                        fmt = decoded_type[i] if i < len(decoded_type) else "UNKNOWN"
                        results.append({
                            'text': text,
                            'format': _map_opencv_format(fmt),
                            'engine': 'opencv'
                        })
            elif isinstance(decoded_info, str) and len(decoded_info) > 0:
                fmt = decoded_type if isinstance(decoded_type, str) else str(decoded_type)
                results.append({
                    'text': decoded_info,
                    'format': _map_opencv_format(fmt),
                    'engine': 'opencv'
                })
                
        except Exception:
            pass
            
    except Exception:
        pass
        
    return results


def _map_opencv_format(fmt) -> str:
    """Map OpenCV barcode type to standard format name."""
    if fmt is None:
        return "UNKNOWN"
        
    fmt_str = str(fmt).upper()
    
    # OpenCV uses numeric constants or strings
    format_map = {
        'EAN_13': 'EAN13',
        'EAN13': 'EAN13',
        'EAN_8': 'EAN8',
        'EAN8': 'EAN8',
        'UPC_A': 'UPC_A',
        'UPCA': 'UPC_A',
        'UPC_E': 'UPC_E',
        'UPCE': 'UPC_E',
        'CODE_128': 'CODE128',
        'CODE128': 'CODE128',
        'CODE_39': 'CODE39',
        'CODE39': 'CODE39',
        'CODE_93': 'CODE93',
        'CODE93': 'CODE93',
        'ITF': 'ITF',
        'CODABAR': 'CODABAR',
    }
    
    return format_map.get(fmt_str, fmt_str)


def is_opencv_barcode_available() -> bool:
    """Check if OpenCV BarcodeDetector is available."""
    return OPENCV_BARCODE_AVAILABLE
