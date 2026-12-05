"""Runtime configuration for the webui backend."""

from dataclasses import dataclass, field
from pathlib import Path
import os
import sys


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    roots: list[Path] = field(default_factory=lambda: [Path.cwd().resolve()])
    python: str = sys.executable
    host: str = "127.0.0.1"
    port: int = 8780
    frontend_dist: Path = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    data_root: Path = field(default_factory=lambda: Path(os.environ.get("WEBUI_DATA_ROOT", "/data/webui")))
    users_root: Path | None = None
    db_path: Path | None = None
    auth_required: bool = True
    cookie_secure: bool = True
    session_days: int = 7
    max_login_attempts: int = 8
    login_window_s: int = 600
    max_gpu_jobs: int = 1
    max_user_gpu_jobs: int = 1
    max_cpu_jobs: int = 2
    max_user_cpu_jobs: int = 1
    max_user_data_gib: int = 50
    min_disk_free_gib: int = 20
    require_gpu_idle: bool = True
    allowed_hosts: list[str] = field(
        default_factory=lambda: ["cli.xingrendoufu.online", "localhost", "127.0.0.1"]
    )

    def __post_init__(self):
        self.roots = [Path(item).expanduser().resolve() for item in (self.roots or [])]
        self.data_root = Path(self.data_root).expanduser().resolve()
        self.users_root = Path(self.users_root).expanduser().resolve() if self.users_root else self.data_root / "users"
        self.db_path = Path(self.db_path).expanduser().resolve() if self.db_path else self.data_root / "webui.db"
        if isinstance(self.allowed_hosts, str):
            self.allowed_hosts = [item.strip() for item in self.allowed_hosts.split(",") if item.strip()]
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.users_root.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        for path in (self.data_root, self.users_root):
            try:
                os.chmod(path, 0o700)
            except OSError:
                pass

    @classmethod
    def from_env(cls):
        roots = [Path(item).expanduser().resolve() for item in os.environ.get("WEBUI_ROOTS", "").split(",") if item]
        return cls(
            roots=roots or [Path.cwd().resolve()],
            python=os.environ.get("WEBUI_PYTHON", sys.executable),
            host=os.environ.get("WEBUI_HOST", "127.0.0.1"),
            port=int(os.environ.get("WEBUI_PORT", "8780")),
            data_root=Path(os.environ.get("WEBUI_DATA_ROOT", "/data/webui")),
            users_root=Path(os.environ["WEBUI_USERS_ROOT"]) if os.environ.get("WEBUI_USERS_ROOT") else None,
            db_path=Path(os.environ["WEBUI_DB"]) if os.environ.get("WEBUI_DB") else None,
            auth_required=not _env_bool("WEBUI_AUTH_DISABLED", False),
            cookie_secure=_env_bool("WEBUI_COOKIE_SECURE", True),
            session_days=int(os.environ.get("WEBUI_SESSION_DAYS", "7")),
            max_login_attempts=int(os.environ.get("WEBUI_MAX_LOGIN_ATTEMPTS", "8")),
            login_window_s=int(os.environ.get("WEBUI_LOGIN_WINDOW_S", "600")),
            max_gpu_jobs=int(os.environ.get("WEBUI_MAX_GPU_JOBS", "1")),
            max_user_gpu_jobs=int(os.environ.get("WEBUI_MAX_USER_GPU_JOBS", "1")),
            max_cpu_jobs=int(os.environ.get("WEBUI_MAX_CPU_JOBS", "2")),
            max_user_cpu_jobs=int(os.environ.get("WEBUI_MAX_USER_CPU_JOBS", "1")),
            max_user_data_gib=int(os.environ.get("WEBUI_MAX_USER_DATA_GIB", "50")),
            min_disk_free_gib=int(os.environ.get("WEBUI_MIN_DISK_FREE_GIB", "20")),
            require_gpu_idle=_env_bool("WEBUI_REQUIRE_GPU_IDLE", True),
            allowed_hosts=[
                item.strip()
                for item in os.environ.get(
                    "WEBUI_ALLOWED_HOSTS",
                    "cli.xingrendoufu.online,localhost,127.0.0.1",
                ).split(",")
                if item.strip()
            ],
        )
