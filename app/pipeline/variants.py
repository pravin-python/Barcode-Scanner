"""
Image variant generator for barcode decoding.
Divided into FAST (standard) and HEAVY (exhaustive) sets.
"""
import cv2
import numpy as np
from typing import List, Tuple

def get_fast_variants(image: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Generate basic variants for standard scanning."""
    variants = []
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    # v1: Gray
    variants.append(("gray", gray))
    
    # v2: CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)
    variants.append(("clahe", clahe_img))
    
    # v3: Otsu
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu", otsu))
    
    # v4: Inverted Otsu
    inverted = cv2.bitwise_not(gray)
    _, inv_otsu = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("inverted_otsu", inv_otsu))
    
    # v5: Sharpen + Otsu
    kernel_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel_sharp)
    _, sharp_otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("sharpen_otsu", sharp_otsu))
    
    # v6: SobelX Emphasis (for 1D)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobelx = cv2.convertScaleAbs(sobelx)
    sobel_norm = cv2.normalize(sobelx, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, sobel_bin = cv2.threshold(sobel_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("sobelx_otsu", sobel_bin))
    
    return variants

def get_heavy_variants(image: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Generate aggressive variants for exhaustive scanning."""
    variants = []
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    # v7: Adaptive Mean
    adapt_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
    variants.append(("adapt_mean", adapt_mean))
    
    # v8: Adaptive Gaussian
    adapt_gauss = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    variants.append(("adapt_gauss", adapt_gauss))
    
    # v9: Strong Denoise + Unsharp + Adaptive
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    kernel_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    unsharp = cv2.filter2D(denoised, -1, kernel_sharp)
    adapt_unsharp = cv2.adaptiveThreshold(unsharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 13, 2)
    variants.append(("denoise_unsharp_adapt", adapt_unsharp))
    
    # v10: Morph Open/Close Series (Connect broken parts / remove noise)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel, iterations=1)
    morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel, iterations=1)
    variants.append(("morph_series", morph))
    
    return variants

def rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
    """Rotate image by 90/180/270 degrees."""
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image
