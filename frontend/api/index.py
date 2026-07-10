"""AI Model Explorer - FastAPI Backend Application."""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HOME"] = "/tmp"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings
from app.utils import get_logger

logger = get_logger("main")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="AI Model Explorer API",
        description="API for analyzing and visualizing HuggingFace model architectures",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routes
    app.include_router(router)

    @app.get("/")
    async def root():
        return {
            "name": "AI Model Explorer API",
            "version": "1.0.0",
            "docs": "/docs",
        }

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    logger.info("AI Model Explorer API initialized")
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
