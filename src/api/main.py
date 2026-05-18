"""FastAPI main application for AI Data Pipeline Platform."""

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime

import google.cloud.logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.middleware.auth import AuthMiddleware
from src.api.routes import predict, models, eval, metrics


CLIENT = None


def setup_logging():
    """Setup Cloud Logging."""
    if os.getenv("GAE_APPLICATION"):
        client = google.cloud.logging.Client()
        client.setup_logging()
    else:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager."""
    setup_logging()
    logging.info("AI Data Pipeline Platform starting up...")
    
    yield
    
    logging.info("AI Data Pipeline Platform shutting down...")


app = FastAPI(
    title="AI Data Pipeline Platform",
    description="Unified ML platform with Vertex AI, BigQuery, and Pub/Sub integration",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.add_middleware(AuthMiddleware)


app.include_router(predict.router, prefix="/v1", tags=["predictions"])
app.include_router(models.router, prefix="/v1", tags=["models"])
app.include_router(eval.router, prefix="/v1", tags=["evaluation"])
app.include_router(metrics.router, prefix="/v1", tags=["metrics"])


@app.get("/", tags=["root"])
async def root():
    """Root endpoint."""
    return {
        "service": "AI Data Pipeline Platform",
        "version": "1.0.0",
        "status": "operational",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/health", tags=["health"])
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logging.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": str(exc),
            "path": str(request.url),
        },
    )


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)