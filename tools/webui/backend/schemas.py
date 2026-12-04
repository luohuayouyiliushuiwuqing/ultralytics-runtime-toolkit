"""Pydantic response models for the unified webui API."""

from typing import Any

from pydantic import BaseModel


class ModelInfo(BaseModel):
    path: str
    name: str
    kind: str
    size: int


class ExportInfo(BaseModel):
    run: str
    run_path: str
    format: str | None
    status: str | None
    artifact: str | None
    artifact_name: str | None
    kind: str | None
    size: int | None
    sha256: str | None
    meta_path: str
    error: str | None


class DataInfo(BaseModel):
    path: str
    name: str
    kind: str
    size: int


class Overview(BaseModel):
    runs: int
    groups: int
    models: int
    exports: int
    val_results: int
    data: int


class ConfigOut(BaseModel):
    roots: list[str]
    python: str


class RunInfo(BaseModel):
    id: str
    path: str
    task: str
    status: str | None
    dataset_root: str | None
    params: int | None
    act: dict[str, int]
    git: dict[str, Any] | None
    packages: dict[str, Any]
    train_metrics: dict[str, Any]
    val_profiles: list[str]
    export_files: list[str]
