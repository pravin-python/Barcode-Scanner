import requests
from fastapi import HTTPException
from app.core.logger import logger

def fetch_image_from_url(url: str, timeout: int = 5, max_size_bytes: int = 6 * 1024 * 1024) -> bytes:
    """
    Fetch image from URL with timeout, size limits, and validation.
    """
    try:
        headers = {
            'User-Agent': 'BarcodeScanner/1.0',
            'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8'
        }
        
        # Stream request to check headers first
        with requests.get(url, timeout=timeout, headers=headers, stream=True) as response:
            response.raise_for_status()
            
            # Content-Type check
            content_type = response.headers.get('Content-Type', '').lower()
            if 'image' not in content_type and 'application/octet-stream' not in content_type:
                 # Be permissive but log
                 logger.warning(f"URL {url} has questionable content-type: {content_type}")

            # Content-Length check (if present)
            content_length = response.headers.get('Content-Length')
            if content_length and int(content_length) > max_size_bytes:
                raise HTTPException(status_code=413, detail=f"Image too large ({content_length} bytes)")
            
            # Download with size limit enforcement
            content = b''
            for chunk in response.iter_content(chunk_size=8192):
                content += chunk
                if len(content) > max_size_bytes:
                    raise HTTPException(status_code=413, detail="Image size exceeded limit during download")
            
            return content
        
    except requests.exceptions.Timeout:
        logger.error(f"Timeout fetching image from {url}")
        raise HTTPException(status_code=408, detail="Image download timeout")
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching image from {url}: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to fetch image: {str(e)}")
