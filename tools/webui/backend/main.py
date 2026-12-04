"""FastAPI application entrypoint for the unified toolkit UI."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .routers import config, data, data_jobs, export, files, models, overview, training, train_jobs, validation, val_jobs

app = FastAPI(title="Ultralytics Toolkit UI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (
    config.router,
    overview.router,
    models.router,
    training.router,
    train_jobs.router,
    validation.router,
    val_jobs.router,
    export.router,
    data.router,
    data_jobs.router,
    files.router,
):
    app.include_router(router)


@app.get("/api/health")
def health():
    return {"status": "ok"}


frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")


def create_app(settings: Settings) -> FastAPI:
    app.state.settings = settings
    return app
