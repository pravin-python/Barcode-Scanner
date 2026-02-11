"""
Perspective correction module.
Using contours to find rotated rectangles and warping them.
"""
import cv2
import numpy as np
from typing import List, Tuple

def correct_perspective(image: np.ndarray) -> List[np.ndarray]:
    """
    Attempt to find rotated barcode regions and warp them to be axis-aligned.
    Returns list of warped images.
    """
    warped_images = []
    
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Basic binarization for contour finding
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
            
        # Check top contours by area
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        
        for c in contours:
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            
            width = int(rect[1][0])
            height = int(rect[1][1])
            
            if width < 20 or height < 20:
                continue
                
            # Perspective transformation
            src_pts = box.astype("float32")
            
            # Sort points to consistent order: tl, tr, br, bl
            # This is simplified; robust ordering is better but this often works for rects
            # Standard minAreaRect output order varies, sorting by sum/diff is safer
            s = src_pts.sum(axis=1)
            diff = np.diff(src_pts, axis=1)
            
            tl = src_pts[np.argmin(s)]
            br = src_pts[np.argmax(s)]
            tr = src_pts[np.argmin(diff)]
            bl = src_pts[np.argmax(diff)]
            
            ordered_src = np.array([tl, tr, br, bl], dtype="float32")
            
            # Destination points
            # Ensure width > height (landscape) if it looks like a linear barcode
            # But don't force it for QR
            dst_w = max(width, height)
            dst_h = min(width, height)
            
            # If original was portrait, we might want to rotate output, but warp doesn't care
            # Let's just map to width/height of rect
            
            # Wait, better logic: Map to the rect size.
            # If we want a specific orientation, we can rotate result later.
            
            dst_pts = np.array([
                [0, 0],
                [width-1, 0],
                [width-1, height-1],
                [0, height-1]
            ], dtype="float32")
            
            # Re-order src to match this dst if we just used raw box order? 
            # Ideally we match src points to the corners of dst rect.
            # Let's keep it simple: minAreaRect gives (center), (w,h), angle
            # We can just get rotation matrix or warp.
            
            # Alternative: simpler rotation instead of full warp if perspective isn't extreme
            angle = rect[2]
            if angle < -45: angle += 90
            
            # Full warp allows correction of skew
            # Let's stick to warp
            # Sort raw box points by x to find left/right, then y for top/bottom
            # This is complex to get right 100%. 
            # Fallback to simple rotation if warping is risky? 
            # Let's try simple rotation first as it's safer for 2D barcodes
            
            M = cv2.getPerspectiveTransform(ordered_src, 
                np.array([[0,0], [dst_w-1, 0], [dst_w-1, dst_h-1], [0, dst_h-1]], dtype="float32"))
            
            warped = cv2.warpPerspective(image, M, (int(dst_w), int(dst_h)))
            warped_images.append(warped)
            
    except Exception:
        pass
        
    return warped_images

def upscale_with_sharpen(image: np.ndarray, scale: float) -> np.ndarray:
    """Upscale image and apply sharpening to recover edges."""
    if scale == 1.0:
        return image
        
    h, w = image.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Lanczos upscaling
    upscaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    # Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(upscaled, -1, kernel)
    
    return sharpened
