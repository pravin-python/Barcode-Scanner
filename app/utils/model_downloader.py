"""
Model downloader for barcode detection YOLO models from Hugging Face.
Supports multiple models running in parallel - returns first detection.
"""
import os
import logging
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Model configurations - both models will be downloaded and used
MODELS = [
    {
        "name": "piero_yolov8s",
        "repo": "Piero2411/YOLOV8s-Barcode-Detection",
        "filename": "YOLOV8s_Barcode_Detection.pt",
        "type": "pt",
        "local_name": "barcode_detector_piero.pt"
    },
    {
        "name": "reza_yolov8",
        "repo": "RezaNavazani/barcode_detection",
        "filename": "ONNX/yolov8_barcode_detection.onnx",
        "type": "onnx",
        "local_name": "barcode_detector_reza.onnx"
    }
]

LOCAL_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")


def ensure_model_directory():
    """Ensure the models directory exists."""
    if not os.path.exists(LOCAL_MODEL_DIR):
        os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)


def download_model(model_config: dict) -> Optional[str]:
    """
    Download a single model from Hugging Face.
    Returns local path or None if failed.
    """
    local_path = os.path.join(LOCAL_MODEL_DIR, model_config["local_name"])
    
    if os.path.exists(local_path):
        logger.info(f"Model {model_config['name']} already exists at {local_path}")
        return local_path
    
    try:
        from huggingface_hub import hf_hub_download
        
        ensure_model_directory()
        
        logger.info(f"Downloading {model_config['name']} from {model_config['repo']}...")
        
        downloaded_path = hf_hub_download(
            repo_id=model_config["repo"],
            filename=model_config["filename"],
            local_dir=LOCAL_MODEL_DIR,
            local_dir_use_symlinks=False
        )
        
        # Move to standard location if needed
        if downloaded_path != local_path and os.path.exists(downloaded_path):
            import shutil
            shutil.copy2(downloaded_path, local_path)
            
        logger.info(f"Model {model_config['name']} downloaded to {local_path}")
        return local_path
        
    except ImportError:
        logger.warning("huggingface_hub not installed. Install with: pip install huggingface_hub")
        return None
    except Exception as e:
        logger.error(f"Failed to download {model_config['name']}: {e}")
        return None


def export_pt_to_onnx(pt_path: str, onnx_path: str) -> Optional[str]:
    """Export PyTorch model to ONNX format."""
    if os.path.exists(onnx_path):
        return onnx_path
        
    try:
        from ultralytics import YOLO
        
        logger.info(f"Exporting {pt_path} to ONNX...")
        model = YOLO(pt_path)
        exported = model.export(format="onnx", imgsz=640, simplify=True)
        
        if exported and os.path.exists(exported):
            import shutil
            shutil.move(exported, onnx_path)
            logger.info(f"Exported to {onnx_path}")
            return onnx_path
            
    except ImportError:
        logger.warning("ultralytics not installed for ONNX export")
    except Exception as e:
        logger.error(f"ONNX export failed: {e}")
        
    return None


def get_all_onnx_models() -> List[Tuple[str, str]]:
    """
    Download all models and convert to ONNX.
    Returns list of (model_name, onnx_path) tuples.
    """
    models = []
    
    for config in MODELS:
        local_path = download_model(config)
        
        if local_path is None:
            continue
            
        if config["type"] == "onnx":
            # Already ONNX
            if os.path.exists(local_path):
                models.append((config["name"], local_path))
        elif config["type"] == "pt":
            # Need to convert
            onnx_path = local_path.replace(".pt", ".onnx")
            converted = export_pt_to_onnx(local_path, onnx_path)
            if converted:
                models.append((config["name"], converted))
            else:
                # Fallback: try to use PT directly if ultralytics available
                models.append((config["name"], local_path))
                
    return models


def get_available_models() -> List[str]:
    """Get list of available model paths (ONNX or PT)."""
    paths = []
    
    for config in MODELS:
        local_path = os.path.join(LOCAL_MODEL_DIR, config["local_name"])
        onnx_path = local_path.replace(".pt", ".onnx") if config["type"] == "pt" else local_path
        
        if os.path.exists(onnx_path):
            paths.append(onnx_path)
        elif os.path.exists(local_path):
            paths.append(local_path)
            
    return paths


def is_any_model_available() -> bool:
    """Check if any model is available."""
    return len(get_available_models()) > 0


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    print("=" * 50)
    print("Barcode Detection Models Downloader")
    print("=" * 50)
    
    models = get_all_onnx_models()
    
    print(f"\nDownloaded/Found {len(models)} models:")
    for name, path in models:
        size_mb = os.path.getsize(path) / 1024 / 1024 if os.path.exists(path) else 0
        print(f"  ✓ {name}: {path} ({size_mb:.2f} MB)")
        
    if models:
        print("\nModels ready! Restart server to use them.")
        sys.exit(0)
    else:
        print("\n✗ No models downloaded")
        sys.exit(1)
