import cv2
import numpy as np

def enhance_roi(roi: np.ndarray) -> np.ndarray:
    """
    Apply basic enhancements to an ROI to improve decodability.
    """
    if roi is None or roi.size == 0:
        return roi
        
    try:
        # 1. Convert to gray if needed
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi
            
        # 2. Sharpening
        kernel = np.array([[0, -1, 0], 
                           [-1, 5,-1], 
                           [0, -1, 0]])
        sharpened = cv2.filter2D(gray, -1, kernel)
        
        # 3. Upscaling if too small
        h, w = sharpened.shape
        if h < 100 or w < 100:
            sharpened = cv2.resize(sharpened, (0,0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            
        return sharpened
    except Exception:
        return roi
