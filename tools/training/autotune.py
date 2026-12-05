#!/usr/bin/env python3
"""YOLO training parameter autotuning MVP (schema autotune/v1).

Subcommands:
  run CONFIG.yaml [--dry-run]   preflight, run probes, decide, write reports
  plan CONFIG.yaml              print the planned probe stages
  report AUTOTUNE_DIR           print a markdown table of probes and decision

This MVP supports the Ultralytics trainer plus an optional command template.
It runs real short training probes, samples GPU/host metrics, and records every
probe so a decision can be traced back to logs and CSV files.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import train as train_lib
from run_tags import git_fingerprint, project_git_fingerprint

SCHEMA = "autotune/v1"
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
GIB = 1024**3
MIB = 1024**2

DEFAULT_BATCH = [64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640]
DEFAULT_WORKERS = [4, 8, 12, 16]
CONTROLLED_TRAIN_KEYS = {
    "model",
    "data",
    "task",
    "imgsz",
    "epochs",
    "batch",
    "workers",
    "cache",
    "amp",
    "device",
    "seed",
    "project",
    "name",
    "exist_ok",
    "val",
    "save",
    "plots",
}


def _section(conf, key):
    value = conf.get(key)
    return value if isinstance(value, dict) else {}


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _as_list(value, default):
    if value is None:
        return list(default)
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _resolve_data(base, value):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (Path(base) / path).resolve()


def _resolve_model(base, value):
    text = str(value)
    path = Path(text).expanduser()
    if path.is_absolute():
        return str(path)
    candidate = Path(base) / path
    if candidate.exists():
        return str(candidate)
    return text


def _probe_id(stage, params):
    if stage == "batch":
        return f"batch_{int(params['batch'])}"
    if stage == "workers":
        return f"workers_{int(params['workers'])}"
    if stage == "cache":
        return f"cache_{str(params['cache']).lower()}"
    if stage == "amp":
        return f"amp_{str(params['amp']).lower()}"
    if stage == "confirm":
        return "confirm"
    return stage


def load_config(path):
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    conf = train_lib.load_yaml(config_path) or {}
    if not isinstance(conf, dict):
        raise ValueError("config must be a YAML mapping")
    base = config_path.parent

    run = _section(conf, "run")
    run.setdefault("name", "autotune")
    run.setdefault("output_dir", "./autotune")
    run.setdefault("resume", True)
    run.setdefault("lock", True)
    run["output_dir"] = str(train_lib.resolve_path(base, run["output_dir"]))
    conf["run"] = run

    trainer = _section(conf, "trainer")
    trainer.setdefault("kind", "ultralytics")
    trainer.setdefault("task", "detect")
    trainer.setdefault("imgsz", 640)
    trainer.setdefault("probe_epochs", 2)
    trainer.setdefault("confirm_epochs", 0)
    trainer.setdefault("device", "0")
    trainer.setdefault("seed", 0)
    trainer.setdefault("base_args", {})
    if "data" not in trainer or "model" not in trainer:
        raise ValueError("trainer.data and trainer.model are required")
    trainer["data"] = str(_resolve_data(base, trainer["data"]))
    trainer["model"] = _resolve_model(base, trainer["model"])
    conf["trainer"] = trainer

    search = _section(conf, "search")
    batch = _section(search, "batch")
    batch.setdefault("mode", "candidates")
    batch.setdefault("candidates", DEFAULT_BATCH)
    batch.setdefault("mem_limit_ratio", 0.92)
    batch.setdefault("throughput_plateau_ratio", 0.03)
    workers = _section(search, "workers")
    workers.setdefault("candidates", DEFAULT_WORKERS)
    workers.setdefault("throughput_ratio", 0.98)
    workers.setdefault("gpu_util_target", 0.95)
    workers.setdefault("cpu_limit_pct", 85)
    cache = _section(search, "cache")
    cache.setdefault("modes", [False, "disk"])
    cache.setdefault("gain_threshold", 0.10)
    cache.setdefault("min_free_disk_gib", 30)
    amp = _section(search, "amp")
    amp.setdefault("candidates", [True])
    search.update({"batch": batch, "workers": workers, "cache": cache, "amp": amp})
    conf["search"] = search

    monitor = _section(conf, "monitor")
    monitor.setdefault("gpu_interval_s", 1)
    monitor.setdefault("host_interval_s", 1)
    monitor.setdefault("gpu_temp_limit_c", 85)
    monitor.setdefault("host_ram_reserve_gib", 8)
    monitor.setdefault("probe_timeout_s", 1800)
    monitor.setdefault("require_gpu_idle", True)
    conf["monitor"] = monitor

    decision = _section(conf, "decision")
    decision.setdefault("require_no_oom", True)
    decision.setdefault("require_exit_zero", True)
    decision.setdefault("prefer_smaller_on_tie", True)
    conf["decision"] = decision

    record = _section(conf, "record")
    record.setdefault("keep_probe_weights", False)
    record.setdefault("write_summary_md", True)
    record.setdefault("write_summary_png", False)
    conf["record"] = record

    return conf, config_path


def validate_config(conf):
    run = conf["run"]
    trainer = conf["trainer"]
    if not ID_RE.match(str(run["name"])):
        raise ValueError("run.name must match [A-Za-z0-9][A-Za-z0-9._-]*")
    if trainer["task"] not in train_lib.TASKS:
        raise ValueError(f"unsupported task: {trainer['task']}")
    if int(trainer["probe_epochs"]) < 1:
        raise ValueError("trainer.probe_epochs must be >= 1")
    if conf["search"]["batch"]["mode"] != "candidates":
        raise ValueError("MVP supports search.batch.mode='candidates' only")
    candidates = [int(value) for value in conf["search"]["batch"]["candidates"]]
    if not candidates or any(value <= 0 for value in candidates):
        raise ValueError("search.batch.candidates must contain positive integers")
    workers = [int(value) for value in conf["search"]["workers"]["candidates"]]
    if not workers or any(value < 0 for value in workers):
        raise ValueError("search.workers.candidates must be non-negative")
    modes = _as_list(conf["search"]["cache"]["modes"], [False, "disk"])
    if not modes or any(str(mode).lower() not in {"false", "disk", "ram"} for mode in modes):
        raise ValueError("search.cache.modes supports false, disk, ram")
    if not _as_list(conf["search"]["amp"]["candidates"], [True]):
        raise ValueError("search.amp.candidates must not be empty")
    data_path = Path(trainer["data"])
    if not data_path.is_file():
        raise FileNotFoundError(f"trainer.data not found: {data_path}")


def _gpu_info():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError, subprocess.CalledProcessError):
        return []
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mib": float(parts[2]),
                }
            )
        except ValueError:
            continue
    return gpus


def _gpu_compute_apps():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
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


def _disk_free_gib(path):
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).free / GIB
    except OSError:
        return 0.0


def preflight(conf, run_dir, config_path=None):
    trainer = conf["trainer"]
    dataset = train_lib.dataset_fingerprint(trainer["data"], task=trainer["task"])
    train_info = (dataset.get("splits") or {}).get("train") or {}
    train_count = int(train_info.get("n_images") or 0)
    if train_count <= 0:
        raise ValueError("dataset has no train images")
    gpus = _gpu_info()
    gpu_total_mib = sum(gpu["memory_total_mib"] for gpu in gpus) if gpus else 0.0
    return {
        "dataset": dataset,
        "train_count": train_count,
        "gpus": gpus,
        "gpu_total_mib": gpu_total_mib,
        "gpu_busy": _gpu_compute_apps(),
        "disk_free_gib": _disk_free_gib(run_dir.parent),
        "environment": train_lib.environment_fingerprint(),
        "project_git": project_git_fingerprint(config_path or trainer["data"]),
        "toolkit_git": git_fingerprint(Path(__file__).resolve().parents[2]),
    }


class ProbeMonitor(threading.Thread):
    def __init__(self, probe_dir, conf, gpu_total_mib):
        super().__init__(daemon=True)
        self.probe_dir = Path(probe_dir)
        self.conf = conf["monitor"]
        self.gpu_total_mib = gpu_total_mib
        self.stop_event = threading.Event()
        self.abort_reason = None
        self.gpu_rows = []
        self.host_rows = []
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._psutil = None
        try:
            import psutil

            self._psutil = psutil
        except ImportError:
            self._psutil = None

    def stop(self):
        self.stop_event.set()
        self.join(timeout=10)

    def run(self):
        gpu_interval = max(0.2, float(self.conf.get("gpu_interval_s", 1)))
        host_interval = max(0.2, float(self.conf.get("host_interval_s", 1)))
        next_gpu = next_host = 0.0
        while not self.stop_event.is_set():
            now = time.time()
            if now >= next_gpu:
                self._sample_gpu(now)
                next_gpu = now + gpu_interval
            if now >= next_host:
                self._sample_host(now)
                next_host = now + host_interval
            self.stop_event.wait(0.2)

    def _sample_gpu(self, now):
        if not self._nvidia_smi:
            return
        try:
            proc = subprocess.run(
                [
                    self._nvidia_smi,
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
        except (OSError, subprocess.SubprocessError, subprocess.CalledProcessError):
            return
        for line in proc.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                row = {
                    "ts": now,
                    "index": int(parts[0]),
                    "util": float(parts[1]),
                    "mem_used_mib": float(parts[2]),
                    "mem_total_mib": float(parts[3]),
                    "temp_c": float(parts[4]),
                    "power_w": float(parts[5]) if parts[5] not in {"", "N/A"} else None,
                }
            except ValueError:
                continue
            self.gpu_rows.append(row)
            if row["temp_c"] > float(self.conf.get("gpu_temp_limit_c", 85)):
                self.abort_reason = self.abort_reason or "gpu_temp"

    def _sample_host(self, now):
        available_gib = total_gib = None
        try:
            values = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    key, _, rest = line.partition(":")
                    values[key] = float(rest.strip().split()[0]) / (1024 * 1024)
            available_gib = values.get("MemAvailable")
            total_gib = values.get("MemTotal")
        except (OSError, ValueError):
            pass
        cpu_pct = None
        if self._psutil is not None:
            try:
                cpu_pct = float(self._psutil.cpu_percent(interval=None))
            except Exception:
                cpu_pct = None
        try:
            load1 = os.getloadavg()[0]
        except OSError:
            load1 = None
        row = {
            "ts": now,
            "ram_available_gib": available_gib,
            "ram_total_gib": total_gib,
            "cpu_pct": cpu_pct,
            "load1": load1,
        }
        self.host_rows.append(row)
        reserve = float(self.conf.get("host_ram_reserve_gib", 8))
        if available_gib is not None and available_gib < reserve:
            self.abort_reason = self.abort_reason or "host_ram"

    def write_csv(self):
        gpu_path = self.probe_dir / "gpu.csv"
        with gpu_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["ts", "index", "util", "mem_used_mib", "mem_total_mib", "temp_c", "power_w"],
            )
            writer.writeheader()
            writer.writerows(self.gpu_rows)
        host_path = self.probe_dir / "host.csv"
        with host_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["ts", "ram_available_gib", "ram_total_gib", "cpu_pct", "load1"]
            )
            writer.writeheader()
            writer.writerows(self.host_rows)

    def gpu_stats(self):
        if not self.gpu_rows:
            return {}, None, None
        utils = sorted(row["util"] for row in self.gpu_rows)
        mem_peak = max(row["mem_used_mib"] for row in self.gpu_rows) / 1024
        temps = [row["temp_c"] for row in self.gpu_rows if row.get("temp_c") is not None]
        ge90 = sum(1 for value in utils if value >= 90) / len(utils) * 100
        return (
            {
                "median": round(statistics.median(utils), 2),
                "p90": round(utils[int(0.9 * (len(utils) - 1))], 2),
                "max": round(max(utils), 2),
                "ge90_pct": round(ge90, 2),
            },
            round(mem_peak, 3),
            round(max(temps), 2) if temps else None,
        )

    def host_stats(self):
        if not self.host_rows:
            return {}
        ram = [row["ram_available_gib"] for row in self.host_rows if row.get("ram_available_gib") is not None]
        cpu = [row["cpu_pct"] for row in self.host_rows if row.get("cpu_pct") is not None]
        loads = [row["load1"] for row in self.host_rows if row.get("load1") is not None]
        return {
            "ram_min_gib": round(min(ram), 2) if ram else None,
            "cpu_median_pct": round(statistics.median(cpu), 2) if cpu else None,
            "load_max": round(max(loads), 2) if loads else None,
        }


def build_command(conf, probe_dir, params, epochs):
    trainer = conf["trainer"]
    probe_dir = Path(probe_dir)
    values = {
        "model": trainer["model"],
        "data": trainer["data"],
        "task": trainer["task"],
        "imgsz": trainer["imgsz"],
        "epochs": epochs,
        "batch": params["batch"],
        "workers": params["workers"],
        "cache": params["cache"],
        "amp": params["amp"],
        "device": trainer["device"],
        "seed": trainer["seed"],
        "project": str(probe_dir.parent),
        "name": probe_dir.name,
        "probe_dir": str(probe_dir),
    }
    template = trainer.get("command")
    if template:
        if isinstance(template, (list, tuple)):
            return [str(part).format(**values) for part in template]
        return shlex.split(str(template).format(**values))

    argv = [
        train_lib.yolo_bin(),
        trainer["task"],
        "train",
        f"model={trainer['model']}",
        f"data={trainer['data']}",
        f"imgsz={trainer['imgsz']}",
        f"epochs={epochs}",
        f"batch={params['batch']}",
        f"workers={params['workers']}",
        f"cache={train_lib._fmt(params['cache'])}",
        f"amp={train_lib._fmt(params['amp'])}",
        f"device={trainer['device']}",
        f"seed={trainer['seed']}",
        f"project={probe_dir.parent}",
        f"name={probe_dir.name}",
        "exist_ok=True",
        "val=False",
        "save=False",
        "plots=False",
    ]
    for key, value in (trainer.get("base_args") or {}).items():
        if key in CONTROLLED_TRAIN_KEYS:
            continue
        argv.append(f"{key}={train_lib._fmt(value)}")
    return argv


def _terminate(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            pass


def _run_process(cmd, log_path, timeout_s, monitor):
    with open(log_path, "wb") as log:
        log.write(("$ " + " ".join(shlex.quote(part) for part in cmd) + "\n").encode())
        log.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        started = time.time()
        while True:
            code = proc.poll()
            if code is not None:
                return code, False, None
            if monitor.abort_reason:
                _terminate(proc)
                return proc.poll(), False, monitor.abort_reason
            if timeout_s and time.time() - started > timeout_s:
                _terminate(proc)
                return proc.poll(), True, "timeout"
            time.sleep(0.5)


def _parse_results(results_path, train_count):
    results_path = Path(results_path)
    if not results_path.is_file():
        return None
    times = []
    rows = 0
    with results_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows += 1
            try:
                times.append(float(row["time"]))
            except (KeyError, TypeError, ValueError):
                continue
    if not times:
        return None
    epoch_times = [times[0]]
    for previous, current in zip(times, times[1:]):
        epoch_times.append(max(0.0, current - previous))
    steady = statistics.median(epoch_times[1:]) if len(epoch_times) > 1 else epoch_times[0]
    throughput = train_count / steady if steady > 0 else None
    return {
        "epochs_completed": rows,
        "epoch_times_s": [round(value, 4) for value in epoch_times],
        "steady_epoch_s": round(steady, 4),
        "throughput_img_s": round(throughput, 3) if throughput else None,
    }


def _read_log(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _detect_oom(text):
    lowered = text.lower()
    return any(
        token in lowered
        for token in (
            "cuda out of memory",
            "outofmemoryerror",
            "out of memory",
            "cublas_status_alloc_failed",
        )
    )


def _detect_nan(text):
    return bool(re.search(r"(?i)(loss\s*=\s*nan|\bnan\s+loss|nan/inf)", text))


def _is_stable(probe, conf, gpu_total_mib):
    if probe.get("status") != "ok":
        return False
    decision = conf["decision"]
    if decision.get("require_exit_zero", True) and probe.get("exit_code") not in (0, None):
        return False
    if decision.get("require_no_oom", True) and probe.get("oom"):
        return False
    if gpu_total_mib > 0 and probe.get("gpu_mem_peak_gib") is not None:
        ratio = float(conf["search"]["batch"].get("mem_limit_ratio", 0.92))
        if probe["gpu_mem_peak_gib"] * 1024 > ratio * gpu_total_mib:
            return False
    return True


def _throughput(probe):
    value = probe.get("throughput_img_s")
    return float(value) if value is not None else 0.0


def _failure_reason(probe):
    if probe.get("oom"):
        return "OOM"
    if probe.get("status") == "timeout":
        return "timeout"
    if probe.get("status") == "aborted":
        return str(probe.get("abort_reason") or "safety abort")
    if probe.get("exit_code") not in (0, None):
        return f"exit {probe.get('exit_code')}"
    if not probe.get("throughput_img_s"):
        return "missing results.csv or throughput"
    return str(probe.get("status") or "failed")


def _memory_reason(probe, conf):
    peak = probe.get("gpu_mem_peak_gib")
    if peak is None:
        return None
    limit = float(conf["search"]["batch"].get("mem_limit_ratio", 0.92))
    return f"peak {peak:.2f} GiB exceeds {limit:.0%} of GPU memory"


def decide_batch(probes, conf, gpu_total_mib):
    batch_probes = [probe for probe in probes if probe.get("stage") == "batch"]
    stable = [probe for probe in batch_probes if _is_stable(probe, conf, gpu_total_mib)]
    reasons = []
    rejected = []
    if not stable:
        for probe in batch_probes:
            reasons.append(f"{probe['probe_id']} failed: {_failure_reason(probe)}")
        return None, reasons, rejected
    best = max(stable, key=_throughput)
    plateau = float(conf["search"]["batch"].get("throughput_plateau_ratio", 0.03))
    best_tp = _throughput(best)
    within = [
        probe
        for probe in stable
        if best_tp <= 0 or (_throughput(probe) >= (1 - plateau) * best_tp)
    ]
    chosen = min(within, key=lambda probe: int(probe["config"]["batch"])) if conf["decision"].get(
        "prefer_smaller_on_tie", True
    ) else best
    chosen_batch = int(chosen["config"]["batch"])
    reasons.append(
        f"batch {chosen_batch} selected: throughput {_throughput(chosen):.1f} img/s, "
        f"peak {chosen.get('gpu_mem_peak_gib')} GiB"
    )
    if chosen is not best:
        reasons.append(
            f"batch {int(best['config']['batch'])} is {(_throughput(best) - _throughput(chosen)) / max(1, _throughput(best)):.1%} "
            f"faster; smaller batch chosen within plateau"
        )
    for probe in batch_probes:
        if probe["probe_id"] == chosen["probe_id"]:
            continue
        if _is_stable(probe, conf, gpu_total_mib):
            reason = _memory_reason(probe, conf) or "not selected (smaller batch preferred within plateau)"
        else:
            reason = _failure_reason(probe)
        rejected.append({"probe_id": probe["probe_id"], "stage": "batch", "reason": reason})
        if not _is_stable(probe, conf, gpu_total_mib):
            reasons.append(f"{probe['probe_id']}: {reason}")
    return chosen, reasons, rejected


def decide_workers(probes, conf, chosen_batch, gpu_total_mib):
    worker_probes = [probe for probe in probes if probe.get("stage") == "workers"]
    stable = [probe for probe in worker_probes if _is_stable(probe, conf, gpu_total_mib)]
    reasons = []
    rejected = []
    if not stable:
        for probe in worker_probes:
            reasons.append(f"{probe['probe_id']} failed: {_failure_reason(probe)}")
        return None, reasons, rejected
    best = max(stable, key=_throughput)
    ratio = float(conf["search"]["workers"].get("throughput_ratio", 0.98))
    target = float(conf["search"]["workers"].get("gpu_util_target", 0.95)) * 100
    cpu_limit = float(conf["search"]["workers"].get("cpu_limit_pct", 85))
    best_tp = _throughput(best)
    eligible = [probe for probe in stable if best_tp <= 0 or _throughput(probe) >= ratio * best_tp]
    gpu_limited = []
    for probe in eligible:
        util = (probe.get("gpu_util") or {}).get("median")
        cpu = probe.get("cpu_pct")
        if util is not None and util < target:
            gpu_limited.append(probe)
            continue
        if cpu is not None and cpu > cpu_limit:
            gpu_limited.append(probe)
            continue
    if gpu_limited:
        eligible = [probe for probe in eligible if probe not in gpu_limited]
    if eligible:
        chosen = min(eligible, key=lambda probe: int(probe["config"]["workers"]))
        reasons.append(
            f"workers {chosen['config']['workers']} selected: throughput {_throughput(chosen):.1f} img/s, "
            f"GPU median {((chosen.get('gpu_util') or {}).get('median'))}"
        )
    else:
        chosen = best
        reasons.append(
            f"no worker count met GPU/CPU targets; using throughput best workers {chosen['config']['workers']} "
            f"(possible dataloader bottleneck)"
        )
    for probe in worker_probes:
        if probe["probe_id"] == chosen["probe_id"]:
            continue
        reason = "not selected" if _is_stable(probe, conf, gpu_total_mib) else _failure_reason(probe)
        rejected.append({"probe_id": probe["probe_id"], "stage": "workers", "reason": reason})
    return chosen, reasons, rejected


def decide_cache(probes, conf, disk_free_gib, gpu_total_mib):
    cache_probes = [probe for probe in probes if probe.get("stage") == "cache"]
    by_mode = {str(probe["config"]["cache"]).lower(): probe for probe in cache_probes}
    baseline = by_mode.get("false")
    disk = by_mode.get("disk")
    reasons = []
    rejected = []
    if baseline is None:
        if disk is not None and _is_stable(disk, conf, gpu_total_mib):
            reasons.append("cache false probe missing; using disk")
            return disk, reasons, rejected
        return None, ["no usable cache probe"], rejected
    if not _is_stable(baseline, conf, gpu_total_mib):
        if disk is not None and _is_stable(disk, conf, gpu_total_mib):
            reasons.append("cache false failed; using disk")
            return disk, reasons, rejected
        return baseline, [f"cache false failed: {_failure_reason(baseline)}"], rejected
    if disk is None or not _is_stable(disk, conf, gpu_total_mib):
        reasons.append("disk cache not selected")
        if disk is not None:
            rejected.append({"probe_id": disk["probe_id"], "stage": "cache", "reason": _failure_reason(disk)})
        return baseline, reasons, rejected
    base_tp = _throughput(baseline)
    gain = (_throughput(disk) - base_tp) / base_tp if base_tp > 0 else 0.0
    threshold = float(conf["search"]["cache"].get("gain_threshold", 0.10))
    min_disk = float(conf["search"]["cache"].get("min_free_disk_gib", 30))
    if gain >= threshold and disk_free_gib >= min_disk:
        reasons.append(f"disk cache selected: +{gain:.1%} throughput, {disk_free_gib:.1f} GiB free")
        rejected.append({"probe_id": baseline["probe_id"], "stage": "cache", "reason": "slower than disk cache"})
        return disk, reasons, rejected
    reasons.append(f"disk cache rejected: gain {gain:.1%}, threshold {threshold:.0%}, free {disk_free_gib:.1f} GiB")
    rejected.append({"probe_id": disk["probe_id"], "stage": "cache", "reason": "gain or disk space below threshold"})
    return baseline, reasons, rejected


def decide_amp(probes, conf, gpu_total_mib):
    amp_probes = [probe for probe in probes if probe.get("stage") == "amp"]
    by_mode = {bool(probe["config"]["amp"]): probe for probe in amp_probes}
    if True in by_mode and _is_stable(by_mode[True], conf, gpu_total_mib):
        return by_mode[True], ["AMP true selected"]
    if False in by_mode and _is_stable(by_mode[False], conf, gpu_total_mib):
        reason = "AMP false selected because AMP true was unstable" if True in by_mode else "AMP false selected (true not probed)"
        return by_mode[False], [reason]
    return None, ["no stable AMP probe"]


def execute_probe(conf, run_dir, preflight_info, state, stage, params, epochs, dry_run=False):
    probe_id = _probe_id(stage, params)
    probe_dir = Path(run_dir) / "probes" / stage / probe_id
    if not dry_run and probe_id in state.get("completed", {}):
        return state["completed"][probe_id]

    command = build_command(conf, probe_dir, params, epochs)
    if dry_run:
        return {
            "probe_id": probe_id,
            "stage": stage,
            "config": {
                "batch": params["batch"],
                "workers": params["workers"],
                "cache": params["cache"],
                "amp": params["amp"],
                "imgsz": conf["trainer"]["imgsz"],
            },
            "status": "planned",
            "command": command,
        }

    probe_dir.mkdir(parents=True, exist_ok=True)
    command_path = probe_dir / "command.txt"
    command_path.write_text(" ".join(shlex.quote(part) for part in command) + "\n", encoding="utf-8")
    log_path = probe_dir / "probe.log"
    started_at = train_lib.now()
    started = time.time()
    monitor = ProbeMonitor(probe_dir, conf, preflight_info["gpu_total_mib"])
    monitor.start()
    try:
        exit_code, timed_out, abort_reason = _run_process(
            command,
            log_path,
            float(conf["monitor"].get("probe_timeout_s", 1800)),
            monitor,
        )
    finally:
        monitor.stop()
        monitor.write_csv()

    duration = time.time() - started
    text = _read_log(log_path)
    results = _parse_results(probe_dir / "results.csv", preflight_info["train_count"])
    oom = _detect_oom(text)
    nan = _detect_nan(text)
    if timed_out or abort_reason:
        status = "timeout" if timed_out else "aborted"
    elif oom:
        status = "oom"
    elif exit_code not in (0, None):
        status = "failed"
    elif nan:
        status = "failed"
    elif results is None:
        status = "failed"
    else:
        status = "ok"

    gpu_util, gpu_mem_peak, gpu_temp_max = monitor.gpu_stats()
    host = monitor.host_stats()
    meta = {
        "probe_id": probe_id,
        "model": Path(conf["trainer"]["model"]).stem,
        "stage": stage,
        "config": {
            "batch": params["batch"],
            "workers": params["workers"],
            "cache": params["cache"],
            "amp": params["amp"],
            "imgsz": conf["trainer"]["imgsz"],
        },
        "status": status,
        "exit_code": exit_code,
        "oom": oom,
        "nan": nan,
        "timed_out": timed_out,
        "abort_reason": abort_reason,
        "epochs_requested": epochs,
        "epochs_completed": (results or {}).get("epochs_completed"),
        "epoch_times_s": (results or {}).get("epoch_times_s", []),
        "steady_epoch_s": (results or {}).get("steady_epoch_s"),
        "throughput_img_s": (results or {}).get("throughput_img_s"),
        "gpu_util": gpu_util,
        "gpu_mem_peak_gib": gpu_mem_peak,
        "gpu_temp_max_c": gpu_temp_max,
        "host_ram_min_gib": host.get("ram_min_gib"),
        "cpu_pct": host.get("cpu_median_pct"),
        "host_load_max": host.get("load_max"),
        "val": None,
        "started_at": started_at,
        "finished_at": train_lib.now(),
        "duration_s": round(duration, 2),
        "command": command,
        "artifacts": {
            "probe_dir": str(probe_dir),
            "log": str(log_path),
            "results_csv": str(probe_dir / "results.csv"),
            "gpu_csv": str(probe_dir / "gpu.csv"),
            "host_csv": str(probe_dir / "host.csv"),
        },
    }
    train_lib.write_json(probe_dir / "meta.json", meta)
    if not conf["record"].get("keep_probe_weights", False):
        shutil.rmtree(probe_dir / "weights", ignore_errors=True)
    state.setdefault("completed", {})[probe_id] = meta
    with open(Path(run_dir) / "probes.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(meta, ensure_ascii=False, default=str) + "\n")
    train_lib.write_json(Path(run_dir) / "state.json", state)
    return meta


def build_decision(conf, probes, preflight_info):
    gpu_total = preflight_info["gpu_total_mib"]
    batch, reasons, rejected = decide_batch(probes, conf, gpu_total)
    selected = {}
    if batch is None:
        return {
            "schema": SCHEMA,
            "selected": None,
            "reasons": reasons,
            "rejected": rejected,
        }, None, None, None
    selected["batch"] = int(batch["config"]["batch"])
    workers, worker_reasons, worker_rejected = decide_workers(
        probes, conf, selected["batch"], gpu_total
    )
    reasons.extend(worker_reasons)
    rejected.extend(worker_rejected)
    if workers is None:
        return {
            "schema": SCHEMA,
            "selected": None,
            "reasons": reasons,
            "rejected": rejected,
        }, None, None, batch
    selected["workers"] = int(workers["config"]["workers"])
    cache, cache_reasons, cache_rejected = decide_cache(probes, conf, preflight_info["disk_free_gib"], gpu_total)
    reasons.extend(cache_reasons)
    rejected.extend(cache_rejected)
    if cache is None:
        return {
            "schema": SCHEMA,
            "selected": None,
            "reasons": reasons,
            "rejected": rejected,
        }, None, None, batch
    selected["cache"] = cache["config"]["cache"]
    amp, amp_reasons = decide_amp(probes, conf, gpu_total)
    reasons.extend(amp_reasons)
    if amp is None:
        return {
            "schema": SCHEMA,
            "selected": None,
            "reasons": reasons,
            "rejected": rejected,
        }, None, None, batch
    selected["amp"] = amp["config"]["amp"]
    return {
        "schema": SCHEMA,
        "selected": selected,
        "reasons": reasons,
        "rejected": rejected,
        "input": {
            "model": conf["trainer"]["model"],
            "data": conf["trainer"]["data"],
            "task": conf["trainer"]["task"],
            "imgsz": conf["trainer"]["imgsz"],
            "train_images": preflight_info["train_count"],
            "gpus": preflight_info["gpus"],
        },
    }, batch, workers, cache


def _summary_table(probes):
    lines = [
        "| probe | stage | config | status | throughput img/s | steady s | peak GiB | GPU med | CPU % | RAM min GiB |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for probe in probes:
        cfg = probe.get("config") or {}
        config = f"b={cfg.get('batch')} w={cfg.get('workers')} cache={cfg.get('cache')} amp={cfg.get('amp')}"
        gpu = (probe.get("gpu_util") or {}).get("median")
        lines.append(
            f"| {probe.get('probe_id')} | {probe.get('stage')} | {config} | {probe.get('status')} | "
            f"{probe.get('throughput_img_s') or '-'} | {probe.get('steady_epoch_s') or '-'} | "
            f"{probe.get('gpu_mem_peak_gib') or '-'} | {gpu if gpu is not None else '-'} | "
            f"{probe.get('cpu_pct') or '-'} | {probe.get('host_ram_min_gib') or '-'} |"
        )
    return "\n".join(lines)


def write_summary(conf, run_dir, probes, decision, preflight_info):
    lines = [
        f"# Autotune {conf['run']['name']}",
        "",
        f"- model: {conf['trainer']['model']}",
        f"- data: {conf['trainer']['data']}",
        f"- task: {conf['trainer']['task']}",
        f"- train images: {preflight_info['train_count']}",
        f"- created: {train_lib.now()}",
        "",
        "## Selected",
        "",
    ]
    selected = decision.get("selected")
    if selected:
        lines.extend(
            [
                f"- batch: {selected.get('batch')}",
                f"- workers: {selected.get('workers')}",
                f"- cache: {selected.get('cache')}",
                f"- amp: {selected.get('amp')}",
            ]
        )
    else:
        lines.append("- no stable configuration found")
    lines.extend(["", "## Reasons", ""])
    lines.extend(f"- {reason}" for reason in decision.get("reasons", []))
    lines.extend(["", "## Rejected", ""])
    for item in decision.get("rejected", []):
        lines.append(f"- {item.get('probe_id')}: {item.get('reason')}")
    lines.extend(["", "## Probes", "", _summary_table(probes), ""])
    text = "\n".join(lines) + "\n"
    if conf["record"].get("write_summary_md", True):
        (Path(run_dir) / "summary.md").write_text(text, encoding="utf-8")
    return text


def write_summary_png(run_dir, probes):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    batches = sorted(
        [probe for probe in probes if probe.get("stage") == "batch" and probe.get("throughput_img_s")],
        key=lambda probe: int(probe["config"]["batch"]),
    )
    workers = sorted(
        [probe for probe in probes if probe.get("stage") == "workers" and probe.get("throughput_img_s")],
        key=lambda probe: int(probe["config"]["workers"]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if batches:
        axes[0].plot(
            [int(probe["config"]["batch"]) for probe in batches],
            [probe["throughput_img_s"] for probe in batches],
            marker="o",
        )
        axes[0].set_xlabel("batch")
        axes[0].set_ylabel("img/s")
        axes[0].set_title("batch throughput")
        axes[0].grid(alpha=0.3)
    if workers:
        axes[1].plot(
            [int(probe["config"]["workers"]) for probe in workers],
            [probe["throughput_img_s"] for probe in workers],
            marker="o",
            color="tab:green",
        )
        axes[1].set_xlabel("workers")
        axes[1].set_ylabel("img/s")
        axes[1].set_title("workers throughput")
        axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(run_dir) / "summary.png", dpi=140)
    plt.close(fig)
    return True


def _load_state(run_dir, conf, config_sha):
    state_path = Path(run_dir) / "state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("config_sha256") != config_sha:
        raise ValueError("config changed since state.json was written; use a new run.name or remove the old run")
    return state


def _acquire_lock(run_dir):
    handle = open(Path(run_dir) / ".autotune.lock", "w", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"another autotune process holds the lock: {run_dir}") from exc
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def _plan_payload(conf, run_dir, preflight_info):
    batch = conf["search"]["batch"]
    workers = conf["search"]["workers"]
    cache = conf["search"]["cache"]
    amp = conf["search"]["amp"]
    probe_root = Path(run_dir) / "probes" / "batch"
    commands = []
    for candidate in sorted({int(value) for value in batch["candidates"]}, reverse=True):
        params = {
            "batch": candidate,
            "workers": int(workers["candidates"][0]),
            "cache": False,
            "amp": bool(amp["candidates"][0]),
        }
        probe_dir = probe_root / _probe_id("batch", params)
        commands.append({"probe_id": _probe_id("batch", params), "command": build_command(conf, probe_dir, params, conf["trainer"]["probe_epochs"])})
    return {
        "run_dir": str(run_dir),
        "train_images": preflight_info["train_count"],
        "gpus": preflight_info["gpus"],
        "gpu_busy": preflight_info.get("gpu_busy") or [],
        "disk_free_gib": round(preflight_info["disk_free_gib"], 2),
        "stages": {
            "batch": sorted({int(value) for value in batch["candidates"]}, reverse=True),
            "workers": [int(value) for value in workers["candidates"]],
            "cache": cache["modes"],
            "amp": amp["candidates"],
            "confirm_epochs": conf["trainer"].get("confirm_epochs", 0),
        },
        "batch_commands": commands,
    }


def prepare_probe_data(conf, run_dir, dataset_info):
    """Write a probe data.yaml with an absolute dataset root for Ultralytics."""
    source = Path(conf["trainer"]["data"])
    payload = train_lib.load_yaml(source) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"data config must be a YAML mapping: {source}")
    payload["path"] = str(dataset_info["root"])
    target = Path(run_dir) / "probe_data.yaml"
    train_lib.save_yaml(target, payload)
    return target


def cmd_plan(args):
    conf, config_path = load_config(args.conf)
    validate_config(conf)
    run_dir = Path(conf["run"]["output_dir"]) / conf["run"]["name"]
    info = preflight(conf, run_dir, config_path)
    print(json.dumps(_plan_payload(conf, run_dir, info), indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_run(args):
    conf, config_path = load_config(args.conf)
    validate_config(conf)
    if args.no_resume:
        conf["run"]["resume"] = False
    run_dir = Path(conf["run"]["output_dir"]) / conf["run"]["name"]
    info = preflight(conf, run_dir, config_path)
    if args.dry_run:
        print(json.dumps(_plan_payload(conf, run_dir, info), indent=2, ensure_ascii=False, default=str))
        return 0

    device = str(conf["trainer"].get("device", "0")).lower()
    if (
        not args.allow_busy_gpu
        and conf["monitor"].get("require_gpu_idle", True)
        and device not in {"cpu", "mps"}
        and info.get("gpu_busy")
    ):
        busy = ", ".join(f"{app['pid']}:{app['process']}" for app in info["gpu_busy"])
        raise RuntimeError(
            f"GPU is busy with other processes ({busy}); stop them or rerun with --allow-busy-gpu"
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = _acquire_lock(run_dir) if conf["run"].get("lock", True) else None
    try:
        config_sha = train_lib.sha256_file(config_path)
        state = _load_state(run_dir, conf, config_sha)
        if state is None:
            if any(item.name != ".autotune.lock" for item in run_dir.iterdir()):
                raise RuntimeError(f"run dir is not empty but state.json is missing: {run_dir}")
            state = {"schema": SCHEMA, "config_sha256": config_sha, "completed": {}, "decision": None}
        elif not conf["run"].get("resume", True):
            raise RuntimeError(f"run dir already exists; use a new run.name or enable run.resume: {run_dir}")

        shutil.copy2(config_path, run_dir / "config.yaml")
        manifest = {
            "schema": SCHEMA,
            "name": conf["run"]["name"],
            "created_at": train_lib.now(),
            "config": conf,
            "config_sha256": config_sha,
            "model": {
                "path": conf["trainer"]["model"],
                "sha256": train_lib.sha256_file(conf["trainer"]["model"])
                if Path(conf["trainer"]["model"]).is_file()
                else None,
            },
            "dataset": info["dataset"],
            "environment": info["environment"],
            "git": {"project": info["project_git"], "toolkit": info["toolkit_git"]},
            "gpus": info["gpus"],
            "train_images": info["train_count"],
        }
        train_lib.write_json(run_dir / "run_manifest.json", manifest)
        train_lib.write_json(run_dir / "state.json", state)
        probe_data = prepare_probe_data(conf, run_dir, info["dataset"])
        manifest["probe_data"] = str(probe_data)
        train_lib.write_json(run_dir / "run_manifest.json", manifest)
        conf["trainer"]["data"] = str(probe_data)
        probes = []

        worker_seed = int(conf["search"]["workers"]["candidates"][0])
        amp_seed = bool(conf["search"]["amp"]["candidates"][0])
        candidates = sorted({int(value) for value in conf["search"]["batch"]["candidates"]}, reverse=True)
        for index, candidate in enumerate(candidates):
            meta = execute_probe(
                conf,
                run_dir,
                info,
                state,
                "batch",
                {"batch": candidate, "workers": worker_seed, "cache": False, "amp": amp_seed},
                int(conf["trainer"]["probe_epochs"]),
            )
            probes.append(meta)
            if _is_stable(meta, conf, info["gpu_total_mib"]):
                if index + 1 < len(candidates):
                    smaller = candidates[index + 1]
                    probes.append(
                        execute_probe(
                            conf,
                            run_dir,
                            info,
                            state,
                            "batch",
                            {"batch": smaller, "workers": worker_seed, "cache": False, "amp": amp_seed},
                            int(conf["trainer"]["probe_epochs"]),
                        )
                    )
                break

        batch, _, _ = decide_batch(probes, conf, info["gpu_total_mib"])
        if batch is not None:
            batch_value = int(batch["config"]["batch"])
            amp_seed = bool(conf["search"]["amp"]["candidates"][0])
            for worker in conf["search"]["workers"]["candidates"]:
                probes.append(
                    execute_probe(
                        conf,
                        run_dir,
                        info,
                        state,
                        "workers",
                        {
                            "batch": batch_value,
                            "workers": int(worker),
                            "cache": False,
                            "amp": amp_seed,
                        },
                        int(conf["trainer"]["probe_epochs"]),
                    )
                )
            workers, _, _ = decide_workers(probes, conf, batch_value, info["gpu_total_mib"])
            if workers is not None:
                worker_value = int(workers["config"]["workers"])
                for mode in conf["search"]["cache"]["modes"]:
                    probes.append(
                        execute_probe(
                            conf,
                            run_dir,
                            info,
                            state,
                            "cache",
                            {
                                "batch": batch_value,
                                "workers": worker_value,
                                "cache": mode,
                                "amp": amp_seed,
                            },
                            int(conf["trainer"]["probe_epochs"]),
                        )
                    )
                cache, _, _ = decide_cache(
                    probes, conf, info["disk_free_gib"], info["gpu_total_mib"]
                )
                if cache is not None:
                    cache_value = cache["config"]["cache"]
                    for amp in conf["search"]["amp"]["candidates"]:
                        probes.append(
                            execute_probe(
                                conf,
                                run_dir,
                                info,
                                state,
                                "amp",
                                {
                                    "batch": batch_value,
                                    "workers": worker_value,
                                    "cache": cache_value,
                                    "amp": bool(amp),
                                },
                                int(conf["trainer"]["probe_epochs"]),
                            )
                        )

        decision, _, _, _ = build_decision(conf, probes, info)

        confirm = None
        if decision.get("selected") and int(conf["trainer"].get("confirm_epochs", 0)) > 0:
            confirm = execute_probe(
                conf,
                run_dir,
                info,
                state,
                "confirm",
                {
                    "batch": decision["selected"]["batch"],
                    "workers": decision["selected"]["workers"],
                    "cache": decision["selected"]["cache"],
                    "amp": decision["selected"]["amp"],
                },
                int(conf["trainer"]["confirm_epochs"]),
            )
            decision["confirm"] = confirm

        state["decision"] = decision
        train_lib.write_json(run_dir / "decision.json", decision)
        train_lib.write_json(run_dir / "state.json", state)
        manifest["decision"] = decision
        manifest["summary_md"] = str(run_dir / "summary.md")
        train_lib.write_json(run_dir / "run_manifest.json", manifest)
        write_summary(conf, run_dir, probes, decision, info)
        if conf["record"].get("write_summary_png", False):
            write_summary_png(run_dir, probes)
        print(json.dumps(decision, indent=2, ensure_ascii=False, default=str))
        return 0 if decision.get("selected") else 1
    finally:
        if lock_handle is not None:
            lock_handle.close()
            try:
                (run_dir / ".autotune.lock").unlink()
            except OSError:
                pass


def cmd_report(args):
    run_dir = Path(args.run_dir).expanduser().resolve()
    decision_path = run_dir / "decision.json"
    probes_path = run_dir / "probes.jsonl"
    if not decision_path.is_file() or not probes_path.is_file():
        raise FileNotFoundError(f"missing decision.json or probes.jsonl in {run_dir}")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    probes = [json.loads(line) for line in probes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = [f"# {run_dir.name}", "", "## Selected", ""]
    if decision.get("selected"):
        for key, value in decision["selected"].items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- no stable configuration")
    lines.extend(["", "## Reasons", ""])
    lines.extend(f"- {reason}" for reason in decision.get("reasons", []))
    lines.extend(["", _summary_table(probes), ""])
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run autotune probes and write decision/report")
    p.add_argument("conf")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--allow-busy-gpu", action="store_true", help="run even if nvidia-smi reports other compute apps")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("plan", help="print planned probe stages without running")
    p.add_argument("conf")
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("report", help="print a decision/probes table")
    p.add_argument("run_dir")
    p.add_argument("-o", "--out")
    p.set_defaults(func=cmd_report)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
