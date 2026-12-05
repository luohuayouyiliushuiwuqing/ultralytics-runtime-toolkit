"""FastAPI application entrypoint for the unified toolkit UI."""

from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .routers import auth, config, data, data_jobs, data_upload, export, files, models, overview, training, train_jobs, validation, val_jobs
from .security import Security

app = FastAPI(
    title="Ultralytics Toolkit UI",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (
    auth.router,
    config.router,
    overview.router,
    models.router,
    training.router,
    train_jobs.router,
    validation.router,
    val_jobs.router,
    export.router,
    data.router,
    data_upload.router,
    data_jobs.router,
    files.router,
):
    app.include_router(router)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self'; font-src 'self' data:; frame-ancestors 'none';",
        )
        return response


class OriginCheckMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin:
                host = (urlparse(origin).hostname or "").lower()
                allowed = {item.lower() for item in request.app.state.settings.allowed_hosts}
                if host not in allowed:
                    return JSONResponse({"detail": "origin not allowed"}, status_code=403)
        return await call_next(request)


@app.get("/api/health")
def health():
    return {"status": "ok"}


frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")


def create_app(settings: Settings) -> FastAPI:
    app.state.settings = settings
    app.state.security = Security(settings)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(OriginCheckMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    return app
