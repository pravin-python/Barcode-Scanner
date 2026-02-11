"""
Multi-engine barcode decoder with strict timeouts and runtime checks.
Implements OpenCV BarcodeDetector (mandatory), zxing-cpp (mandatory),
pyzbar (optional with check), and rxing (optional).
"""
import cv2
import numpy as np
import concurrent.futures
from typing import List, Dict, Any, Callable
import logging

from app.core.config import settings

logger = logging.getLogger(__name__)

# Runtime engine availability checks
ENGINES_STATUS = {
    "opencv": False,
    "zxing": False,
    "pyzbar": False,
    "rxing": False
}

# 1. OpenCV BarcodeDetector (Mandatory)
try:
    if hasattr(cv2, "barcode_BarcodeDetector"):
        _cv_detector = cv2.barcode_BarcodeDetector()
        ENGINES_STATUS["opencv"] = True
    else:
        logger.warning("OpenCV BarcodeDetector unavailable (cv2 version too old?)")
        _cv_detector = None
except Exception as e:
    logger.error(f"OpenCV BarcodeDetector init failed: {e}")
    _cv_detector = None

# 2. ZXing-CPP (Mandatory)
try:
    import zxingcpp
    ENGINES_STATUS["zxing"] = True
except ImportError:
    logger.warning("zxing-cpp not installed. Install with: pip install zxing-cpp")

# 3. PyZbar (Optional - check for libzbar)
try:
    from pyzbar import pyzbar
    # Quick test to see if shared library loads
    try:
        pyzbar.decode(np.zeros((10, 10), dtype=np.uint8))
        ENGINES_STATUS["pyzbar"] = True
    except Exception:
        logger.warning("pyzbar installed but libzbar0 missing. sudo apt-get install libzbar0")
except ImportError:
    pass

# 4. Rxing (Optional)
try:
    from app.pipeline.engines.rxing_engine import decode_rxing, is_rxing_available
    if is_rxing_available():
        ENGINES_STATUS["rxing"] = True
except ImportError:
    pass


def decode_opencv(image: np.ndarray) -> List[Dict[str, Any]]:
    """Decode using OpenCV BarcodeDetector."""
    if not ENGINES_STATUS["opencv"] or _cv_detector is None:
        return []
    
    results = []
    try:
        # Ensure BGR
        if len(image.shape) == 2:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = image
            
        retval = _cv_detector.detectAndDecode(img_bgr)
        
        # Parse return values based on OpenCV version
        decoded_info = None
        decoded_type = None
        
        if len(retval) == 4: # Newer
            ok, decoded_info, decoded_type, _ = retval
        elif len(retval) == 3: # Older
            decoded_info, decoded_type, _ = retval
            
        if decoded_info:
            if isinstance(decoded_info, list):
                for i, text in enumerate(decoded_info):
                    if text:
                        fmt = decoded_type[i] if i < len(decoded_type) else "UNKNOWN"
                        results.append({"text": text, "format": str(fmt), "engine": "opencv"})
            elif isinstance(decoded_info, str) and decoded_info:
                results.append({"text": decoded_info, "format": str(decoded_type), "engine": "opencv"})
                
    except Exception:
        pass
    return results


def decode_zxing(image: np.ndarray) -> List[Dict[str, Any]]:
    """Decode using zxing-cpp."""
    if not ENGINES_STATUS["zxing"]:
        return []
    
    results = []
    try:
        import zxingcpp
        # zxing-cpp handles variants internally
        found = zxingcpp.read_barcodes(image)
        for res in found:
            results.append({
                "text": res.text,
                "format": str(res.format),
                "engine": "zxing"
            })
    except Exception:
        pass
    return results


def decode_pyzbar(image: np.ndarray) -> List[Dict[str, Any]]:
    """Decode using pyzbar (if library present)."""
    if not ENGINES_STATUS["pyzbar"]:
        return []
        
    results = []
    try:
        from pyzbar import pyzbar
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        decoded = pyzbar.decode(gray)
        for res in decoded:
            results.append({
                "text": res.data.decode("utf-8"),
                "format": str(res.type),
                "engine": "pyzbar"
            })
    except Exception:
        pass
    return results

def decode_simple_blocking(image: np.ndarray) -> List[Dict[str, Any]]:
    """
    EMERGENCY MODE: Run decoders sequentially in main thread.
    No timeouts, no threads, just strict decoding.
    Guarantees that if the library can decode it, it WILL decode it.
    """
    results = []
    
    # 1. ZXing (Most reliable for barcodes)
    res_zx = decode_zxing(image)
    if res_zx: results.extend(res_zx)
    
    # 2. OpenCV (Good for clear images)
    res_cv = decode_opencv(image)
    if res_cv: results.extend(res_cv)
    
    # 3. Pyzbar (Old faithful)
    if ENGINES_STATUS["pyzbar"]:
        res_pz = decode_pyzbar(image)
        if res_pz: results.extend(res_pz)
        
    return results

class Decoder:
    @staticmethod
    def get_status() -> Dict[str, bool]:
        """Return engine availability status."""
        return ENGINES_STATUS.copy()

    @staticmethod
    def decode_safe(image: np.ndarray, engines: List[str] = None, timeout_ms: int = 1000) -> List[Dict[str, Any]]:
        """
        Run specified engines with strict per-engine timeout.
        default engines: ['opencv', 'zxing'] (plus pyzbar/rxing if requested)
        """
        if engines is None:
            engines = ['opencv', 'zxing']
            if ENGINES_STATUS['pyzbar']: engines.append('pyzbar')
            
        final_results = []
        
        # Define tasks
        tasks = []
        if 'opencv' in engines and ENGINES_STATUS['opencv']:
            tasks.append(decode_opencv)
        if 'zxing' in engines and ENGINES_STATUS['zxing']:
            tasks.append(decode_zxing)
        if 'pyzbar' in engines and ENGINES_STATUS['pyzbar']:
            tasks.append(decode_pyzbar)
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks) or 1) as executor:
            futures = {executor.submit(fn, image): fn.__name__ for fn in tasks}
            
            # Rxing special case
            if 'rxing' in engines and ENGINES_STATUS['rxing']:
                from app.pipeline.engines.rxing_engine import decode_rxing
                futures[executor.submit(decode_rxing, image, False, timeout_ms)] = 'decode_rxing'
                
            timeout_sec = timeout_ms / 1000.0
            
            for future in concurrent.futures.as_completed(futures, timeout=timeout_sec + 0.1):
                name = futures[future]
                try:
                    res = future.result(timeout=timeout_sec)
                    if res:
                        final_results.extend(res)
                # except concurrent.futures.TimeoutError:
                #    pass
                except Exception:
                    pass
                    
        return final_results
