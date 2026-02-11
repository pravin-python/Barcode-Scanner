from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.api.routes import router as api_router

def get_application():
    app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION)
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    app.include_router(api_router)
    
    @app.on_event("startup")
    async def startup_event():
        from app.pipeline.decode import Decoder
        from app.core.logger import logger
        status = Decoder.get_status()
        logger.info(f"Engine Status: {status}")
    
    return app

app = get_application()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
