"""
Multi-model YOLO-based barcode detector.
Uses multiple models in parallel - returns first detection.
Supports: Piero2411/YOLOV8s-Barcode-Detection and RezaNavazani/barcode_detection
"""
import os
import cv2
import numpy as np
import concurrent.futures
from typing import List, Optional
from app.core.config import settings
from app.core.logger import logger
from app.pipeline.roi_classical import get_classical_rois

# Check for ONNX Runtime
ONNX_AVAILABLE = False
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    pass

# ... (omitted) ...

    @staticmethod
    def get_classical_rois(image: np.ndarray) -> List[list]:
        """Get ROIs using classical CV method."""
        return get_classical_rois(image, max_rois=settings.MAX_CLASSICAL_ROIS)


class YOLODetector:
    """Single YOLO model detector."""
    
    def __init__(self, model_path: str, name: str):
        self.name = name
        self.model_path = model_path
        self.session = None
        self.input_name = None
        self.input_shape = None
        self._load_model()
        
    def _load_model(self):
        if not ONNX_AVAILABLE:
            return
            
        if not os.path.exists(self.model_path):
            logger.warning(f"Model not found: {self.model_path}")
            return
            
        try:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            available = ort.get_available_providers()
            providers = [p for p in providers if p in available]
            
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = self.session.get_inputs()[0].shape
            
            logger.info(f"Loaded model {self.name}: {self.model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load {self.name}: {e}")
            self.session = None
            
    def detect(self, image: np.ndarray, conf_thres: float = 0.25) -> List[list]:
        """Detect barcodes. Returns [[x1, y1, x2, y2, score], ...]"""
        if self.session is None:
            return []
            
        try:
            img_h, img_w = image.shape[:2]
            input_size = 640
            
            # Resize with padding
            scale = min(input_size / img_w, input_size / img_h)
            new_w, new_h = int(img_w * scale), int(img_h * scale)
            resized = cv2.resize(image, (new_w, new_h))
            
            padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
            pad_x = (input_size - new_w) // 2
            pad_y = (input_size - new_h) // 2
            padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
            
            # Preprocess
            blob = padded.astype(np.float32) / 255.0
            blob = np.transpose(blob, (2, 0, 1))
            blob = np.expand_dims(blob, 0)
            
            # Inference
            outputs = self.session.run(None, {self.input_name: blob})
            predictions = outputs[0]
            
            detections = []
            
            # Parse YOLOv8 output
            if len(predictions.shape) == 3:
                if predictions.shape[1] < predictions.shape[2]:
                    predictions = predictions.transpose(0, 2, 1)
                    
                boxes = predictions[0]
                
                for box in boxes:
                    x_c, y_c, w, h = box[:4]
                    scores = box[4:]
                    conf = float(np.max(scores)) if len(scores) > 0 else 0
                    
                    if conf < conf_thres:
                        continue
                        
                    x1 = (x_c - w/2 - pad_x) / scale
                    y1 = (y_c - h/2 - pad_y) / scale
                    x2 = (x_c + w/2 - pad_x) / scale
                    y2 = (y_c + h/2 - pad_y) / scale
                    
                    x1 = max(0, min(img_w, x1))
                    y1 = max(0, min(img_h, y1))
                    x2 = max(0, min(img_w, x2))
                    y2 = max(0, min(img_h, y2))
                    
                    if (x2 - x1) > 10 and (y2 - y1) > 5:
                        detections.append([x1, y1, x2, y2, conf])
                        
            # NMS
            detections = self._nms(detections)
            return detections[:settings.MAX_ROIS]
            
        except Exception as e:
            logger.debug(f"{self.name} detection error: {e}")
            return []
            
    def _nms(self, boxes: List[list], iou_thres: float = 0.5) -> List[list]:
        if not boxes:
            return []
        boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
        keep = []
        while boxes:
            current = boxes.pop(0)
            keep.append(current)
            boxes = [b for b in boxes if self._iou(current[:4], b[:4]) < iou_thres]
        return keep
        
    @staticmethod
    def _iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2-x1) * max(0, y2-y1)
        area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        return inter / (area1 + area2 - inter) if (area1 + area2 - inter) > 0 else 0


class MultiModelDetector:
    """
    Multi-model detector - runs models in parallel, returns first result.
    """
    
    def __init__(self):
        self.detectors: List[YOLODetector] = []
        self.session = None  # For backward compatibility
        self._load_all_models()
        
    def _load_all_models(self):
        """Load all available YOLO models."""
        if not settings.ENABLE_DL_DETECTOR:
            logger.info("Deep learning detector disabled")
            return
            
        try:
            from app.utils.model_downloader import get_available_models, LOCAL_MODEL_DIR
            
            model_paths = get_available_models()
            
            if not model_paths:
                # Try to download
                from app.utils.model_downloader import get_all_onnx_models
                models = get_all_onnx_models()
                model_paths = [p for _, p in models]
                
            for path in model_paths:
                if path.endswith('.onnx') and os.path.exists(path):
                    name = os.path.basename(path).replace('.onnx', '')
                    det = YOLODetector(path, name)
                    if det.session is not None:
                        self.detectors.append(det)
                        
            if self.detectors:
                self.session = True  # Mark as available
                logger.info(f"Loaded {len(self.detectors)} YOLO models for parallel detection")
            else:
                logger.warning("No YOLO models loaded for detection")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            
    def detect(self, image: np.ndarray, conf_thres: float = 0.25) -> List[list]:
        """
        Run all models in parallel, return first non-empty result.
        """
        if not self.detectors:
            return []
            
        # If only one model, run directly
        if len(self.detectors) == 1:
            return self.detectors[0].detect(image, conf_thres)
            
        # Run in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.detectors)) as executor:
            futures = {
                executor.submit(d.detect, image, conf_thres): d.name 
                for d in self.detectors
            }
            
            for future in concurrent.futures.as_completed(futures, timeout=0.5):
                try:
                    result = future.result(timeout=0.1)
                    if result:
                        model_name = futures[future]
                        logger.debug(f"Detection from {model_name}: {len(result)} boxes")
                        return result
                except Exception:
                    pass
                    
        return []

    @staticmethod
    def refine_roi_perspective(image: np.ndarray, roi_box: list) -> List[np.ndarray]:
        """Refine ROI with perspective correction."""
        refined = []
        x1, y1, x2, y2 = map(int, roi_box[:4])
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        refined.append(crop)
        
        try:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest = max(contours, key=cv2.contourArea)
                rect = cv2.minAreaRect(largest)
                box = cv2.boxPoints(rect)
                box = np.int0(box)
                
                width, height = int(rect[1][0]), int(rect[1][1])
                if height > width:
                    width, height = height, width
                    
                if width > 20 and height > 10:
                    src_pts = box.astype("float32")
                    dst_pts = np.array([[0, height-1], [0, 0], [width-1, 0], [width-1, height-1]], dtype="float32")
                    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                    warped = cv2.warpPerspective(crop, M, (width, height))
                    if warped.size > 0:
                        refined.append(warped)
        except Exception:
            pass
            
        return refined

    @staticmethod
    def get_classical_rois(image: np.ndarray) -> List[list]:
        """Get ROIs using classical CV method."""
        return get_classical_rois(image, max_rois=settings.MAX_CLASSICAL_ROIS)


# Singleton instance
detector = MultiModelDetector()
