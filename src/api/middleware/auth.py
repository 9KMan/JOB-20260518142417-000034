"""API key authentication middleware."""

import os
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.security import APIKeyHeader

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

ALLOWED_API_KEYS: set[str] = set()


def load_api_keys() -> None:
    """Load API keys from environment variable."""
    keys_env = os.getenv("ALLOWED_API_KEYS", "")
    if keys_env:
        for key in keys_env.split(","):
            key = key.strip()
            if key:
                ALLOWED_API_KEYS.add(key)


load_api_keys()


async def verify_api_key(request: Request) -> Optional[str]:
    """
    Verify the API key from request headers.
    
    Returns the API key if valid, None otherwise.
    """
    api_key = request.headers.get("X-API-Key")
    
    if not api_key:
        return None
    
    if api_key in ALLOWED_API_KEYS:
        return api_key
    
    return None


class AuthMiddleware(BaseHTTPMiddleware):
    """Middleware to enforce API key authentication."""
    
    EXCLUDED_PATHS: set[str] = {
        "/",
        "/health",
        "/v1/metrics",
        "/docs",
        "/openapi.json",
        "/redoc",
    }
    
    async def dispatch(self, request: Request, call_next):
        """Process request and verify API key."""
        if request.url.path in self.EXCLUDED_PATHS or request.url.path.startswith("/docs"):
            return await call_next(request)
        
        api_key = await verify_api_key(request)
        
        if api_key is None:
            return JSONResponse(
                status_code=401,
                content={
                    "error": "Unauthorized",
                    "message": "Invalid or missing API key",
                }
            )
        
        request.state.api_key = api_key
        return await call_next(request)


def require_api_key(header: str = API_KEY_HEADER) -> str:
    """
    Dependency to require API key in route handlers.
    
    Raises HTTPException if API key is missing or invalid.
    """
    import inspect
    
    async def dependency():
        from fastapi import Depends, HTTPException, status
        
        async def get_key(key: Optional[str] = Depends(header)):
            if key is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="API key is required"
                )
            if key not in ALLOWED_API_KEYS:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Invalid API key"
                )
            return key
        
        return await get_key()
    
    return dependency