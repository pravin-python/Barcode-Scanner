"""
Updated route handler adding /debug_scan and robust error handling.
"""
from fastapi import APIRouter, HTTPException, Query
from app.api.schemas import ScanRequest, ScanResponse
from app.utils.http import fetch_image_from_url
from app.utils.image import decode_image_bytes
from app.utils.timer import Timer
from app.pipeline.orchestrator import ScanOrchestrator
from app.core.logger import logger
import traceback

router = APIRouter()

@router.get("/health")
async def health():
    return {"status": "ok", "service": "barcode_ai_scanner_v2"}

@router.post("/scan", response_model=ScanResponse)
async def scan_barcode(req: ScanRequest):
    timer = Timer()
    timer.start()
    
    try:
        # 1. Fetch Image
        image_bytes = fetch_image_from_url(str(req.image_url))
        if not image_bytes or len(image_bytes) == 0:
             return ScanResponse(ok=False, latency_ms=0, error="Empty or failed download")
             
        # 2. Decode Image
        image = decode_image_bytes(image_bytes)
        if image is None:
             return ScanResponse(ok=False, latency_ms=0, error="Invalid image format (must be standard image)")
             
        h, w = image.shape[:2]
        logger.info(f"ScanReq: {w}x{h} budget={req.time_budget_ms} exhaustive={req.exhaustive}")
        
        # 3. Initialize Orchestrator
        orchestrator = ScanOrchestrator(
            time_budget_ms=req.time_budget_ms,
            exhaustive=req.exhaustive,
            debug=req.debug
        )
        
        # 4. Execute Pipeline
        results = await orchestrator.scan(
            image=image,
            formats=req.formats,
            return_all=req.return_all
        )
        
        total_time = timer.stop()
        
        # Construct Debug Info
        debug_info = None
        if req.debug:
            debug_info = orchestrator.stats.copy()
            # Include last 20 attempts log if failed or requested
            if not results or req.return_all:
                debug_info['attempts_log'] = orchestrator.attempt_log[-20:]
        
        return ScanResponse(
            ok=bool(results),
            results=results,
            latency_ms=total_time,
            attempts_count=orchestrator.stats['total_attempts'],
            debug_summary=debug_info
        )
        
    except Exception as e:
        logger.error(f"Scan API error: {e}")
        # traceback.print_exc()
        return ScanResponse(
            ok=False,
            latency_ms=timer.elapsed_ms,
            error=f"Internal processing error: {str(e)}"
        )

@router.get("/debug_scan")
async def debug_scan(
    image_url: str = Query(...), 
    exhaustive: bool = False
):
    """Convenience endpoint for debugging in browser."""
    req = ScanRequest(
        image_url=image_url, 
        exhaustive=exhaustive, 
        return_all=True,
        debug=True,
        time_budget_ms=5000  # High budget for debug
    )
    return await scan_barcode(req)
