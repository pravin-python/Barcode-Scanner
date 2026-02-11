"""
SAFE BASELINE + ENHANCED Orchestrator.
Guarantees Stage 0 execution.
Does not regress on common barcodes.
"""
import asyncio
import concurrent.futures
import time
import cv2
import numpy as np
from typing import List, Optional, Dict, Any, Set

from app.core.config import settings
from app.core.logger import logger
from app.pipeline.budget import TimeBudget
from app.pipeline.decode import Decoder
from app.pipeline.variants import get_fast_variants, get_heavy_variants, rotate_image
from app.pipeline.detect import detector
from app.pipeline.roi_classical import get_classical_rois
from app.pipeline.tiling import generate_tiles
from app.pipeline.perspective import correct_perspective, upscale_with_sharpen
from app.pipeline.validate import filter_results, deduplicate_results

# Pre-defined scale sets
SCALES_BASELINE = [0.5, 0.75, 1.0, 1.5] # Added 0.5 for large images
SCALES_FAST = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]

class ScanOrchestrator:
    def __init__(
        self,
        time_budget_ms: int = None,
        exhaustive: bool = False,
        debug: bool = True,
        **kwargs # Ignore others for compatibility
    ):
        self.exhaustive = exhaustive
        self.debug = debug
        
        # Determine budget
        default_budget = settings.TIME_BUDGET_EXHAUSTIVE if exhaustive else settings.TIME_BUDGET_MS
        max_tasks = settings.MAX_TOTAL_TASKS_EXHAUSTIVE if exhaustive else settings.MAX_TOTAL_TASKS
        
        self.budget = TimeBudget(budget_ms=time_budget_ms or default_budget, max_tasks=max_tasks)
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=settings.MAX_THREADS)
        
        self.seen_texts: Set[str] = set()
        self.final_results: List[Dict[str, Any]] = []
        self.attempt_log: List[Dict] = []
        
        # Breakdown counters
        self.stats = {
            "stage0": 0, "stage1": 0, "stage2": 0, "stage3": 0, "stage4": 0, 
            "total_attempts": 0, "success": False
        }

    def _record_attempt(self, stage: str, meta: Dict, error: str = None):
        """Log attempt details for debug."""
        if not self.debug: return
        entry = {
            "stage": stage,
            "error": str(error) if error else None,
            "ts": round(self.budget.elapsed_ms(), 1)
        }
        entry.update(meta)
        self.attempt_log.append(entry)
        # Keep log size reasonable
        if len(self.attempt_log) > 50:
            self.attempt_log.pop(0)

    def _add_result(self, result: Dict, formats: Optional[List[str]], metadata: Dict = None) -> bool:
        """Add result if valid and not duplicate."""
        if formats and result.get('format') not in formats:
            return False
        
        # Create unique key (text + format)
        key = f"{result['text']}_{result['format']}"
        if key in self.seen_texts:
            return False
            
        self.seen_texts.add(key)
        
        # Enrich result
        result['latency_ms'] = self.budget.elapsed_ms()
        if metadata:
            result.update(metadata)
        
        self.final_results.append(result)
        self.stats['success'] = True
        return True

    def _process_decoded(self, decoded_list: List[Dict], formats: Optional[List[str]], metadata: Dict = None) -> List[Dict]:
        validated = filter_results(decoded_list, formats)
        new_results = []
        for res in validated:
            if self._add_result(res, formats, metadata.copy() if metadata else {}):
                new_results.append(res)
        return new_results

    async def _execute_batch(self, tasks: List[tuple], stage: str, formats: List[str], return_all: bool) -> bool:
        """
        Execute a batch of decode tasks.
        tasks: List of (image, engines_list, metadata_dict)
        Returns: True if success (and we should stop), False otherwise.
        """
        if not tasks:
            return False
            
        futures_map = {}
        pending = set()
        
        for img, engines, meta in tasks:
            if not self.budget.can_launch():
                break
                
            self.budget.record_task()
            self.stats['total_attempts'] += 1
            self.stats[stage] += 1
            
            # Submit to executor safely
            try:
                # IMPORTANT: wrap in asyncio.wrap_future to use in await
                f = self.executor.submit(Decoder.decode_safe, img, engines, settings.PER_ATTEMPT_TIMEOUT)
                af = asyncio.wrap_future(f)
                futures_map[af] = meta
                pending.add(af)
            except Exception as e:
                self._record_attempt(stage, meta, f"Submit error: {e}")

        if not pending:
            return False
            
        # Wait for results
        found_any = False
        while pending and not self.budget.is_expired():
            try:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED, timeout=0.02)
                
                for af in done:
                    meta = futures_map.get(af, {})
                    try:
                        results = af.result() # Raises if task failed
                        self._record_attempt(stage, meta, None)
                        
                        hits = self._process_decoded(results, formats, meta)
                        if hits:
                            found_any = True
                            if not return_all:
                                return True # Early exit success!
                                
                    except Exception as e:
                        self._record_attempt(stage, meta, f"Exec error: {e}")
                        
            except Exception:
                break
                
        # cleanup pending
        if pending:
            for p in pending:
                p.cancel()
        
        return found_any and not return_all

    async def scan(
        self,
        image: np.ndarray,
        formats: Optional[List[str]] = None,
        return_all: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Execute Pipeline:
        Stage 0: Baseline (OpenCV only) - Fast & Safe
        Stage 1: Multi-Engine Baseline
        Stage 2: Robust Multi-Scale
        Stage 3: ROI Detection
        Stage 4: Tiling Fallback
        """
        
        # ============ STAGE -1: EMERGENCY BASELINE (Blocking, No Timeouts) ============
        # Runs basic decoders sequentially to guarantee success on easy images
        try:
            from app.pipeline.decode import decode_simple_blocking
            simple_results = decode_simple_blocking(image)
            if simple_results:
                hits = self._process_decoded(simple_results, formats, {'path': 'baseline_blocking'})
                if hits and not return_all:
                    return self.final_results
        except Exception as e:
            logger.error(f"Emergency baseline failed: {e}")

        # ============ STAGE 0: BASELINE (OpenCV Only) ============
        # Must run first to guarantee no regression on easy codes
        stage0_tasks = []
        # Baseline Engines
        all_engines = ['opencv', 'zxing']
        if settings.ENABLE_PYZBAR: all_engines.append('pyzbar')
        
        # Original
        stage0_tasks.append((image, ['opencv'], {'scale': 1.0, 'path': 'st0_orig'}))
        
        # Basic Scales
        h, w = image.shape[:2]
        for s in SCALES_BASELINE: # 0.75, 1.0, 1.5
            if s == 1.0: continue
            new_w, new_h = int(w * s), int(h * s)
            if new_w < 50 or new_h < 50: continue
            scaled = cv2.resize(image, (new_w, new_h))
            stage0_tasks.append((scaled, ['opencv'], {'scale': s, 'path': 'st0_scale'}))
            
        if await self._execute_batch(stage0_tasks, "stage0", formats, return_all):
            return self.final_results

        # ============ STAGE 1: MULTI-ENGINE BASELINE ============
        # Try zxing/pyzbar on same base scales
        stage1_tasks = []
        engines = ['zxing']
        if settings.ENABLE_PYZBAR: engines.append('pyzbar')
        
        # Re-use same scales logic
        stage1_tasks.append((image, engines, {'scale': 1.0, 'path': 'st1_orig'}))
        for s in SCALES_BASELINE:
            if s == 1.0: continue
            new_w, new_h = int(w * s), int(h * s)
            if new_w < 50 or new_h < 50: continue
            scaled = cv2.resize(image, (new_w, new_h))
            stage1_tasks.append((scaled, engines, {'scale': s, 'path': 'st1_scale'}))
        
        # Rotated 90 (Vertical Barcodes)
        rot90 = rotate_image(image, 90)
        stage1_tasks.append((rot90, engines, {'rotation': 90, 'path': 'st1_rot90'}))
            
        if await self._execute_batch(stage1_tasks, "stage1", formats, return_all):
            return self.final_results
            
        # ============ STAGE 2: ROBUST PREPROCESS + MULTI-SCALE ============
        if self.budget.remaining_ms() > 40:
            stage2_tasks = []
            all_engines = ['opencv', 'zxing']
            if settings.ENABLE_PYZBAR: all_engines.append('pyzbar')
            
            # Fast Variants
            variants = get_fast_variants(image)
            
            # For each variant, try a few scales
            scales = SCALES_FAST if self.exhaustive else [0.5, 1.0, 2.0]
            
            for tag, var_img in variants:
                if not self.budget.can_launch(): break
                
                # Check variance
                for s in scales:
                    if s == 1.0:
                        stage2_tasks.append((var_img, all_engines, {'preprocess': tag, 'scale': 1.0, 'path': 'st2_var'}))
                    else:
                        h, w = var_img.shape[:2]
                        new_w, new_h = int(w * s), int(h * s)
                        if new_w < 50 or new_h < 50: continue
                        scaled = cv2.resize(var_img, (new_w, new_h))
                        stage2_tasks.append((scaled, all_engines, {'preprocess': tag, 'scale': s, 'path': 'st2_var_scale'}))
            
            if await self._execute_batch(stage2_tasks, "stage2", formats, return_all):
                return self.final_results

        # ============ STAGE 3: ROI AUTO-FIND ============
        if self.budget.remaining_ms() > 30:
            stage3_tasks = []
            
            # Parallel ROI Generation
            rois = []
            
            # 1. Classical
            try:
                cl_rois = get_classical_rois(image, settings.MAX_CLASSICAL_ROIS)
                for r in cl_rois:
                    rois.append((r, 'classical'))
            except Exception: pass
            
            # 2. DL Detector
            if settings.ENABLE_DL_DETECTOR:
                try:
                    dl_rois = detector.detect(image, settings.MIN_CONFIDENCE)
                    for r in dl_rois:
                        rois.append((r, 'yolo'))
                except Exception: pass
            
            # Sort and Limit
            rois.sort(key=lambda x: x[0][4] if len(x[0])>4 else 0, reverse=True)
            rois = rois[:settings.MAX_ROIS]
            
            for roi_data, source in rois:
                x1, y1, x2, y2 = map(int, roi_data[:4])
                h, w = image.shape[:2]
                # Clamp with safe margin
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 - x1 < 10 or y2 - y1 < 10: continue
                
                crop = image[y1:y2, x1:x2]
                if crop.size == 0: continue
                
                # Basic decode on ROI
                stage3_tasks.append((crop, all_engines, {'path': f'st3_roi_{source}'}))
                
                # Upscale ROI (Critical for small barcodes)
                for s in [2.0, 4.0]:
                    up = upscale_with_sharpen(crop, s)
                    stage3_tasks.append((up, all_engines, {'path': f'st3_roi_{source}_up', 'scale': s}))
                
                # Rotations (ROI often contains vertical code)
                for angle in [90, 270]:
                     rot_roi = rotate_image(crop, angle)
                     stage3_tasks.append((rot_roi, all_engines, {'path': f'st3_roi_{source}_rot', 'rotation': angle}))
                     
                # Perspective (Exhaustive only or if high confidence)
                if self.exhaustive:
                    warped_list = correct_perspective(crop)
                    for w_img in warped_list:
                         stage3_tasks.append((w_img, all_engines, {'path': f'st3_roi_{source}_warp', 'perspective': True}))

            if await self._execute_batch(stage3_tasks, "stage3", formats, return_all):
                return self.final_results
                
        # ============ STAGE 4: TILING FALLBACK ============
        if self.exhaustive and self.budget.remaining_ms() > 30 and not self.final_results:
             stage4_tasks = []
             tiles = generate_tiles(image, grids=[2, 3], overlap=0.12)
             
             for tile_img, _, idx in tiles:
                 if not self.budget.can_launch(): break
                 stage4_tasks.append((tile_img, all_engines, {'path': 'st4_tile', 'tile': idx}))
                 
                 # Upscale tile
                 up = upscale_with_sharpen(tile_img, 2.0)
                 stage4_tasks.append((up, all_engines, {'path': 'st4_tile_up', 'tile': idx}))
                 
             await self._execute_batch(stage4_tasks, "stage4", formats, return_all)

        return deduplicate_results(self.final_results)
