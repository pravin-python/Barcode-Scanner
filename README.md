# Barcode AI Scanner - Maximum Effort Edition

A high-performance FastAPI service for detecting and decoding barcodes from challenging images using a **5-Stage Maximum Effort Pipeline**.

## Features

- **Auto-Find Capability**: Automatically locates barcodes anywhere in the image
- **Multi-Stage Pipeline**: 5 stages from super-fast to aggressive last-resort
- **Multi-Engine Decoding**: zxing-cpp, pyzbar, rxing (parallel with timeouts)
- **Classical + Deep Learning ROI**: Works even without YOLO model
- **Small Barcode Optimization**: Tiling, upscaling (2x-8x), 1D enhancement
- **Strict Time Budgeting**: Configurable budget with task caps
- **Rich Metadata**: ROI source, upscale factor, preprocess tag, rotation

## Pipeline Stages

1. **Stage 0 (Super-Fast)**: Quick decode on original image
2. **Stage 1 (Fan-out)**: 8 variants × rotations × engines in parallel
3. **Stage 2 (Auto-Find ROI)**: Classical + YOLO detection → crop → upscale → enhance → decode
4. **Stage 3 (Tile Fallback)**: 2x2/3x3 grids → ROI inside tiles → upscale → decode
5. **Stage 4 (Last Resort)**: Aggressive rxing try_harder (if `aggressive=true`)

## Installation

```bash
pip install -r requirements.txt
```

**Optional**: Place YOLO ONNX model at `models/barcode_detector.onnx` for deep learning detection.

## Usage

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### API

**POST /scan**

```json
{
  "image_url": "https://example.com/product.jpg",
  "formats": ["EAN13", "UPC_A"],
  "time_budget_ms": 60,
  "aggressive": false,
  "small_barcode_mode": true,
  "max_tiles": 9,
  "upscale_max": 8
}
```

**Response**

```json
{
  "ok": true,
  "results": [{
    "text": "1234567890123",
    "format": "EAN13",
    "engine": "zxing-cpp",
    "latency_ms": 35.2,
    "path": "stage2_roi_classical",
    "roi": [100, 200, 300, 280],
    "roi_source": "classical",
    "upscale_factor": 4.0,
    "preprocess_tag": "clahe"
  }],
  "latency_ms": 35.2
}
```

## Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `TIME_BUDGET_MS` | 60 | Total time budget in ms |
| `MAX_TOTAL_TASKS` | 120 | Hard cap on parallel tasks |
| `MAX_TILES` | 9 | Maximum tiles (3x3 grid) |
| `UPSCALE_FACTORS` | [2,4,6,8] | Scale factors for small ROIs |
| `PER_ATTEMPT_MS` | 12 | Timeout per engine call |

## Graceful Fallbacks

- **No YOLO model**: Uses classical ROI finder (always available)
- **No rxing**: Skips rxing, uses zxing-cpp + pyzbar
- **Invalid image**: Returns `{"ok": false, "error": "..."}` (never crashes)

## Limitations

- Extremely damaged/cropped barcodes may still fail
- Very high-resolution images (>10MB) may be slow
- Some rotations beyond 0/90/180/270 require perspective correction
