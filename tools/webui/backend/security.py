"""Authentication, per-user workspace isolation, audit and GPU job gating."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import HTTPException, Request

from .config import Settings

SESSION_COOKIE = "webui_session"
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,31}$")
USER_DIRS = ("models", "runs", "val", "exports", "data", ".bp-uploads", ".bp-defaults")
LOGGER = logging.getLogger("webui.security")


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def inside(path, roots):
    try:
        target = Path(path).expanduser().resolve()
    except OSError:
        return False
    for root in roots:
        try:
            if target == root or root in target.parents:
                return True
        except OSError:
            continue
    return False


def _hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$16384$8$1$" + salt.hex() + "$" + digest.hex()


def _verify_password(stored: str, password: str) -> bool:
    try:
        algo, n, r, p, salt_hex, digest_hex = stored.split("$", 5)
        if algo != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


@dataclass(frozen=True)
class User:
    username: str
    role: str
    root: Path

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def public(self) -> dict:
        return {"username": self.username, "role": self.role, "root": str(self.root)}


class Security:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db_path = Path(settings.db_path)
        self.users_root = Path(settings.users_root)
        self._lock = threading.RLock()
        self._login_failures: dict[tuple[str, str], list[float]] = {}
        self._ip_failures: dict[str, list[float]] = {}
        self._slots: dict[str, tuple[str, str]] = {}
        self.init_db()
        self.bootstrap()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    disabled INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_login TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    expires_ts REAL NOT NULL,
                    last_seen_ts REAL NOT NULL,
                    ip TEXT,
                    user_agent TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    username TEXT,
                    action TEXT NOT NULL,
                    detail TEXT,
                    ip TEXT
                )
                """
            )
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def bootstrap(self):
        with self._lock, self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count:
            return
        password = os.environ.get("WEBUI_ADMIN_PASSWORD")
        username = os.environ.get("WEBUI_ADMIN_USER", "admin")
        if password:
            try:
                self.create_user(username, password, role="admin")
                LOGGER.warning("bootstrapped admin user %s from WEBUI_ADMIN_PASSWORD", username)
            except ValueError as exc:
                LOGGER.error("failed to bootstrap admin user: %s", exc)
        else:
            LOGGER.warning(
                "no WebUI users exist; set WEBUI_ADMIN_PASSWORD or run manage_users.py before login"
            )

    # ---- users ----
    def ensure_user_root(self, username: str) -> Path:
        if not USERNAME_RE.match(username):
            raise ValueError("invalid username")
        root = self.users_root / username
        root.mkdir(parents=True, exist_ok=True)
        for name in USER_DIRS:
            (root / name).mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        return root

    def _row_user(self, row) -> User | None:
        if row is None or row["disabled"]:
            return None
        root = self.ensure_user_root(row["username"])
        return User(username=row["username"], role=row["role"], root=root)

    def get_user(self, username: str) -> User | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return self._row_user(row)

    def create_user(self, username: str, password: str, role: str = "user") -> User:
        username = username.strip()
        if not USERNAME_RE.match(username):
            raise ValueError("username must match [A-Za-z0-9][A-Za-z0-9._-]{1,31}")
        if role not in {"admin", "user"}:
            raise ValueError("role must be admin or user")
        password_hash = _hash_password(password)
        with self._lock, self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO users(username, password, role, disabled, created_at) VALUES (?, ?, ?, 0, ?)",
                    (username, password_hash, role, now_iso()),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"user already exists: {username}") from exc
        root = self.ensure_user_root(username)
        return User(username=username, role=role, root=root)

    def set_password(self, username: str, password: str):
        password_hash = _hash_password(password)
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE users SET password = ? WHERE username = ?", (password_hash, username))
            if cur.rowcount == 0:
                raise ValueError(f"user not found: {username}")
            conn.execute("DELETE FROM sessions WHERE username = ?", (username,))

    def set_disabled(self, username: str, disabled: bool):
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE users SET disabled = ? WHERE username = ?", (1 if disabled else 0, username))
            if cur.rowcount == 0:
                raise ValueError(f"user not found: {username}")
            if disabled:
                conn.execute("DELETE FROM sessions WHERE username = ?", (username,))

    def list_users(self) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT username, role, disabled, created_at, last_login FROM users ORDER BY username"
            ).fetchall()
        return [dict(row) for row in rows]

    def count_users(self) -> int:
        with self._lock, self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    # ---- login / sessions ----
    def _prune_attempts(self, now: float):
        window = max(1, self.settings.login_window_s)
        for key in list(self._login_failures):
            values = [value for value in self._login_failures[key] if now - value <= window]
            if values:
                self._login_failures[key] = values
            else:
                self._login_failures.pop(key, None)
        for key in list(self._ip_failures):
            values = [value for value in self._ip_failures[key] if now - value <= window]
            if values:
                self._ip_failures[key] = values
            else:
                self._ip_failures.pop(key, None)

    def login_allowed(self, ip: str, username: str) -> bool:
        now = time.monotonic()
        with self._lock:
            self._prune_attempts(now)
            key = (ip, username)
            return (
                len(self._login_failures.get(key, [])) < self.settings.max_login_attempts
                and len(self._ip_failures.get(ip, [])) < self.settings.max_login_attempts * 3
            )

    def record_login_failure(self, ip: str, username: str):
        now = time.monotonic()
        with self._lock:
            self._login_failures.setdefault((ip, username), []).append(now)
            self._ip_failures.setdefault(ip, []).append(now)

    def clear_login_failures(self, ip: str, username: str):
        with self._lock:
            self._login_failures.pop((ip, username), None)

    def authenticate(self, username: str, password: str, ip: str = "") -> User | None:
        username = username.strip()
        if not self.login_allowed(ip, username):
            self.audit(username, "login", "rate limited", ip)
            raise HTTPException(status_code=429, detail="登录尝试过多，请稍后再试")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row is None or row["disabled"] or not _verify_password(row["password"], password):
            self.record_login_failure(ip, username)
            self.audit(username, "login", "failed", ip)
            return None
        self.clear_login_failures(ip, username)
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE users SET last_login = ? WHERE username = ?", (now_iso(), username))
        self.audit(username, "login", "ok", ip)
        return self._row_user(row)

    def create_session(self, user: User, request: Request) -> tuple[str, int]:
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        now = time.time()
        expires = now + self.settings.session_days * 86400
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions(token_hash, username, created_ts, expires_ts, last_seen_ts, ip, user_agent) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    token_hash,
                    user.username,
                    now,
                    expires,
                    now,
                    request.client.host if request.client else "",
                    request.headers.get("user-agent", "")[:300],
                ),
            )
        return token, int(self.settings.session_days * 86400)

    def session_user(self, token: str | None) -> User | None:
        if not token:
            return None
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT username, expires_ts FROM sessions WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_ts"]) < now:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                return None
            conn.execute("UPDATE sessions SET last_seen_ts = ? WHERE token_hash = ?", (now, token_hash))
        return self.get_user(row["username"])

    def delete_session(self, token: str | None):
        if not token:
            return
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    # ---- audit ----
    def audit(self, username: str | None, action: str, detail: str = "", ip: str = ""):
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT INTO audit(ts, username, action, detail, ip) VALUES (?, ?, ?, ?, ?)",
                    (now_iso(), username or "", action, detail[-2000:], ip),
                )
        except Exception:
            LOGGER.exception("failed to write audit record")

    # ---- GPU / job slots ----
    def gpu_compute_apps(self) -> list[dict]:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return []
        try:
            proc = subprocess.run(
                [exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
        except (OSError, subprocess.SubprocessError, subprocess.CalledProcessError):
            return []
        apps = []
        for line in proc.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 2:
                apps.append({"pid": parts[0], "process": parts[1], "memory": parts[2] if len(parts) > 2 else ""})
        return apps

    def acquire_slot(self, username: str, kind: str = "gpu") -> str | None:
        kind = kind if kind in {"gpu", "cpu"} else "cpu"
        limit = self.settings.max_gpu_jobs if kind == "gpu" else self.settings.max_cpu_jobs
        per_user = (
            self.settings.max_user_gpu_jobs if kind == "gpu" else self.settings.max_user_cpu_jobs
        )
        with self._lock:
            if sum(1 for _, slot_kind in self._slots.values() if slot_kind == kind) >= limit:
                return None
            if (
                sum(1 for owner, slot_kind in self._slots.values() if owner == username and slot_kind == kind)
                >= per_user
            ):
                return None
            token = secrets.token_hex(12)
            self._slots[token] = (username, kind)
            return token

    def release_slot(self, token: str | None):
        if not token:
            return
        with self._lock:
            self._slots.pop(token, None)

    def active_slots(self) -> list[dict]:
        with self._lock:
            return [{"token": token, "username": owner, "kind": kind} for token, (owner, kind) in self._slots.items()]

    def disk_free_gib(self) -> float:
        try:
            return shutil.disk_usage(self.users_root).free / (1024**3)
        except OSError:
            return 0.0

    def audit_events(self, limit: int = 100) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT ts, username, action, detail, ip FROM audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]
