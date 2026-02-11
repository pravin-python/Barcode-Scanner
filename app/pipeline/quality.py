import cv2
import numpy as np

def estimate_image_quality(image: np.ndarray) -> dict:
    """
    Estimate image quality metrics to decide on heavy processing.
    Returns dictionary with scores.
    """
    scores = {
        "blur_score": 0.0,
        "contrast_score": 0.0,
        "is_low_quality": False
    }
    
    try:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # 1. Blur detection using Laplacian Variance
        # Low variance < 100 usually means blurry
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        scores["blur_score"] = laplacian_var
        
        # 2. Contrast check using RMS contrast or simple min/max
        # Histogram entropy or simple std dev is fast
        contrast_score = gray.std()
        scores["contrast_score"] = contrast_score
        
        # Heuristic decision
        # If very blurry or very low contrast, flag as low quality
        if laplacian_var < 100 or contrast_score < 20:
            scores["is_low_quality"] = True
            
        return scores
        
    except Exception:
        return scores
