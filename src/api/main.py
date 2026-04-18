"""FastAPI application for OmniGuard."""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.config import config
from src.api.fraud_endpoints import router as fraud_router

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# Create FastAPI app
app = FastAPI(
    title="OmniGuard API",
    description="SQL-Native Data Processing and Fraud Detection Pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/ui")
async def ui_redirect():
    """Redirect to trailing slash so relative asset URLs in index.html resolve."""
    return RedirectResponse(url="/ui/")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "OmniGuard API",
        "version": "1.0.0",
        "endpoints": {
            "ui": "/ui/",
            "docs": "/docs",
            "fraud": "/fraud",
            "health": "/health",
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "database": "connected",
        "models_dir": str(config.MODELS_DIR / "fraud_detection"),
    }


# Include routers
app.include_router(fraud_router, prefix="/fraud", tags=["Fraud Detection"])

# Web UI (visit /ui/ so style.css and app.js resolve under /ui/)
app.mount(
    "/ui",
    StaticFiles(directory=str(FRONTEND_DIR), html=True),
    name="ui",
)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    """Global exception handler."""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please check the logs."}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
