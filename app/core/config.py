"""
Configuration settings for the SAFE BASELINE + ULTRA Barcode Scanner.
"""
import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # App
    PROJECT_NAME: str = "BarcodeAI Maximum Scanner"
    APP_NAME: str = "BarcodeAI Maximum Scanner" # Alias
    VERSION: str = "2.0.0"
    LOG_LEVEL: str = "INFO"
    
    # Server
    HOST: str = "10.0.101.117"
    PORT: int = 2002
    
    # Budgets (Aggressive defaults for "Scan Anything")
    TIME_BUDGET_MS: int = 3000        # 3 seconds default
    TIME_BUDGET_EXHAUSTIVE: int = 5000 # 5 seconds max
    
    # Caps
    MAX_TOTAL_TASKS: int = 500
    MAX_TOTAL_TASKS_EXHAUSTIVE: int = 1000
    MAX_THREADS: int = 16            # Keep thread count sane
    
    # Engine Flags
    ENABLE_OPENCV: bool = True
    ENABLE_ZXING: bool = True
    ENABLE_PYZBAR: bool = True
    ENABLE_RXING: bool = True
    ENABLE_DL_DETECTOR: bool = True
    
    # Limits
    MAX_ROIS: int = 8
    MAX_CLASSICAL_ROIS: int = 5
    MAX_TILES: int = 9
    
    # Tuning
    PER_ATTEMPT_TIMEOUT: int = 2000   # ms - Increased for safety
    MIN_CONFIDENCE: float = 0.25
    
    # Paths
    # Prefer CUDA provider if available
    ONNX_PROVIDERS: list = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    
    class Config:
        case_sensitive = True

settings = Settings()
