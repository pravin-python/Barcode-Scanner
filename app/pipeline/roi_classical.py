"""
Classical ROI proposer.
Uses image processing chains to find barcode-like regions.
"""
import cv2
import numpy as np
from typing import List

def get_classical_rois(image: np.ndarray, max_rois: int = 8) -> List[list]:
    """
    Find potential barcode regions using classical CV ops.
    Pipeline: Gray -> CLAHE -> Sobel X/Y -> Blur -> Morph Close -> Threshold -> Contours
    """
    rois = []
    h, w = image.shape[:2]
    image_area = w * h
    if image_area == 0: return []

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # Gradient
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        
        # Barcodes often have high gradient in one direction 
        # But we can look for high gradient magnitude generally or difference
        gradient = cv2.subtract(cv2.convertScaleAbs(grad_x), cv2.convertScaleAbs(grad_y))
        gradient = cv2.convertScaleAbs(gradient)
        
        # Blur
        blurred = cv2.GaussianBlur(gradient, (9, 9), 0)
        
        # Threshold
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morph Close - rectangular kernel to connect bars
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Clean up
        closed = cv2.erode(closed, None, iterations=2)
        closed = cv2.dilate(closed, None, iterations=4)
        
        cnts, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = []
        for c in cnts:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cw * ch
            
            # Simple filters
            if area < image_area * 0.005: continue # Too small
            if area > image_area * 0.9: continue   # Too big
            
            aspect = cw / float(ch)
            if aspect < 0.2 or aspect > 15: continue
            
            # Density
            rect_area = cw * ch
            contour_area = cv2.contourArea(c)
            solidity = contour_area / float(rect_area) if rect_area > 0 else 0
            
            # Score
            score = solidity * (1.0 if (1.0 < aspect < 8.0) else 0.5)
            
            candidates.append([x, y, x+cw, y+ch, score])
            
        candidates.sort(key=lambda x: x[4], reverse=True)
        rois = candidates[:max_rois]
        
    except Exception:
        pass
        
    return rois
