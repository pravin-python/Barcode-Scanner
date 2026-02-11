from typing import List, Optional, Any, Dict
from pydantic import BaseModel, HttpUrl, Field


class ScanRequest(BaseModel):
    image_url: HttpUrl = Field(..., description="URL of the image to scan")
    formats: Optional[List[str]] = Field(None, description="List of allowed barcode formats (e.g. EAN13, UPC_A)")
    time_budget_ms: Optional[int] = Field(None, description="Max execution time in milliseconds")
    max_rois: Optional[int] = Field(None, description="Max regions of interest to process")
    min_confidence: Optional[float] = Field(0.25, description="Minimum confidence for detector")
    
    # Advanced flags
    aggressive: bool = Field(True, description="Enable moderately aggressive strategies")
    exhaustive: bool = Field(True, description="Enable MAXIMUM effort (slow!) strategies")
    return_all: bool = Field(False, description="If True, returns all found codes, otherwise first valid one")
    debug: bool = Field(True, description="Include detailed debug metadata")
    
    # Tuning overrides
    small_barcode_mode: bool = Field(True, description="Enable multi-scale and tiling for small barcodes")
    max_tiles: Optional[int] = Field(None, description="Max tiles to split image into")
    upscale_max: Optional[int] = Field(8, description="Maximum scale factor for upscaling")


class ScanResult(BaseModel):
    text: str
    format: str
    engine: str
    latency_ms: float
    path: Optional[str] = None
    roi: Optional[List[int]] = None
    
    # Debug metadata
    roi_source: Optional[str] = None
    scale: Optional[float] = 1.0
    tile_index: Optional[int] = None
    upscale_factor: Optional[float] = None
    preprocess_tag: Optional[str] = None
    crop_tag: Optional[str] = None
    perspective_corrected: bool = False
    rotation: Optional[int] = 0
    inverted: Optional[bool] = False
    attempts_count: Optional[int] = None
    
    class Config:
        extra = "allow"  # Allow extra debug fields from orchestrator


class ScanResponse(BaseModel):
    ok: bool
    results: List[ScanResult] = []
    latency_ms: float
    error: Optional[str] = None
    attempts_count: Optional[int] = None
    debug_summary: Optional[Dict[str, Any]] = None
