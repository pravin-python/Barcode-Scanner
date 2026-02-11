from fastapi.testclient import TestClient
from app.main import app
from unittest.mock import patch

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

@patch("app.api.routes.fetch_image_from_url")
@patch("app.api.routes.decode_image_bytes")
@patch("app.pipeline.orchestrator.ScanOrchestrator.scan")
def test_scan_calls_pipeline(mock_scan, mock_decode, mock_fetch):
    # Setup Mocks
    mock_fetch.return_value = b'fake_image_bytes'
    mock_decode.return_value = None # We mock the image object too in orchestrator if needed, but orchestrator mocks result
    
    mock_scan_result = [{
        "text": "123456789", 
        "format": "EAN13", 
        "engine": "mock",
        "latency_ms": 10.0
    }]
    
    # We need to mock the coroutine return
    async def async_return():
        return mock_scan_result
    mock_scan.return_value = async_return()

    payload = {
        "image_url": "http://example.com/foo.jpg",
        "time_budget_ms": 50
    }
    
    response = client.post("/scan", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] == True
    assert len(data["results"]) == 1
    assert data["results"][0]["text"] == "123456789"
