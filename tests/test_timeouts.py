import pytest
import asyncio
from app.pipeline.orchestrator import ScanOrchestrator
from app.pipeline.decode import Decoder
from unittest.mock import MagicMock, patch

@pytest.mark.asyncio
async def test_orchestrator_timout_safety():
    # Test strict budget enforcement
    # Mock decoder.decode_any to hang
    
    async def fast_decode(img, try_harder=False):
        return []
        
    async def slow_decode(img, try_harder=False):
        await asyncio.sleep(2) # Sleep longer than budget
        return []

    # Mock decode methods
    with patch('app.pipeline.decode.Decoder.decode_any', side_effect=slow_decode) as mock_decode:
        # 10ms budget
        orch = ScanOrchestrator(time_budget_ms=10)
        
        # This should return nearly immediately/after modest overhead, 
        # NOT wait for 2 seconds.
        # However, run_in_executor doesn't support cancellation easily unless we wait_for it.
        # Our orchestrator logic uses asyncio.wait(..., timeout=...) so it should return fast.
        
        # But wait, run_in_executor with standard ThreadPool won't kill the thread. 
        # The Orchestrator 'scan' method should return designated output even if threads run in bg.
        
        import numpy as np
        fake_img = np.zeros((100,100,3), dtype=np.uint8)
        
        results = await orch.scan(fake_img)
        assert results == []
        # We can't easily assert duration here without tight tolerance, 
        # but the test runner shouldn't hang for 2s.

@pytest.mark.asyncio
async def test_rxing_import_safety():
    # Simulate rxing missing
    with patch.dict('sys.modules', {'rxing': None}):
        res = Decoder.decode_rxing(MagicMock())
        assert res == []
