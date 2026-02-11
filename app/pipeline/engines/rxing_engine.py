"""
Safe rxing wrapper with timeout and format mapping.
Gracefully handles missing rxing package.
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Optional
import concurrent.futures

# Format mapping from rxing to standard names
RXING_FORMAT_MAP = {
    "EAN_13": "EAN13",
    "EAN_8": "EAN8",
    "UPC_A": "UPC_A",
    "UPC_E": "UPC_E",
    "CODE_128": "CODE128",
    "CODE_39": "CODE39",
    "CODE_93": "CODE93",
    "ITF": "ITF",
    "CODABAR": "CODABAR",
    "QR_CODE": "QR_CODE",
    "DATA_MATRIX": "DATAMATRIX",
    "PDF_417": "PDF417",
    "AZTEC": "AZTEC",
}

# Check if rxing is available
RXING_AVAILABLE = False
try:
    import rxing
    RXING_AVAILABLE = True
except ImportError:
    pass


def decode_rxing(
    image: np.ndarray,
    try_harder: bool = False,
    timeout_ms: int = 12
) -> List[Dict[str, Any]]:
    """
    Decode barcode using rxing with timeout protection.
    
    Args:
        image: Input image (grayscale or BGR)
        try_harder: Enable aggressive decoding (slower)
        timeout_ms: Maximum time for decode attempt
        
    Returns:
        List of {text, format, engine} dicts
    """
    if not RXING_AVAILABLE:
        return []
        
    results = []
    
    try:
        # Convert to PNG bytes for rxing
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        success, buffer = cv2.imencode('.png', gray)
        if not success:
            return []
            
        png_bytes = buffer.tobytes()
        
        # Run decode with timeout
        def do_decode():
            try:
                result = rxing.decode_memory(png_bytes, try_harder=try_harder)
                if result and hasattr(result, 'text'):
                    fmt = getattr(result, 'format', 'UNKNOWN')
                    # Map format
                    std_fmt = RXING_FORMAT_MAP.get(str(fmt), str(fmt))
                    return [{
                        'text': result.text,
                        'format': std_fmt,
                        'engine': 'rxing'
                    }]
            except Exception:
                pass
            return []
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(do_decode)
            try:
                results = future.result(timeout=timeout_ms / 1000.0)
            except concurrent.futures.TimeoutError:
                pass
            except Exception:
                pass
                
    except Exception:
        pass
        
    return results


def is_rxing_available() -> bool:
    """Check if rxing package is installed."""
    return RXING_AVAILABLE
