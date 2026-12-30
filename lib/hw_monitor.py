"""Amostragem de máquina durante o treino (TCC1 SystemHealthLogger + CPU).

CSV contínuo (flush por linha) com GPU via nvidia-smi, CPU (utilização, clock,
temperatura se o SO expor, TDP de placa) e RAM. O loop de treino em
`lib.engine.fit` liga isto sozinho; os notebooks só mostram o relatório.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore

Cfg = dict[str, Any]

CSV_NAME = "system_health.csv"
SUMMARY_NAME = "hardware_summary.json"
REPORT_NAME = "hardware_report.md"
FIG_NAME = "06_hardware_maquina.png"

NVIDIA_QUERY = (
    "name,pstate,temperature.gpu,fan.speed,power.draw,power.limit,"
    "utilization.gpu,utilization.memory,memory.used,memory.free,memory.total,"
    "clocks.sm,clocks.mem,"
    "clocks_throttle_reasons.sw_power_cap,"
    "clocks_throttle_reasons.hw_slowdown,"
    "clocks_throttle_reasons.sw_thermal_slowdown"
)

# TDP / PPT de placa (não é potência medida). Usado se o YAML não trouxer.
CPU_SPEC: dict[str, dict[str, Any]] = {
    "9900x": {
        "tdp_w": 120.0,
        "power_limit_w": 162.0,
        "base_mhz": 4400.0,
        "boost_mhz": 5600.0,
        "label": "AMD Ryzen 9 9900X",
    },
    "13650hx": {
        "tdp_w": 55.0,
        "power_limit_w": 157.0,
        "base_mhz": 2600.0,
        "boost_mhz": 4900.0,
        "label": "Intel Core i7-13650HX",
    },
    "3820": {
        "tdp_w": 130.0,
        "power_limit_w": 130.0,
        "base_mhz": 3600.0,
        "boost_mhz": 3800.0,
        "label": "Intel Core i7-3820",
    },
}

CSV_FIELDS: tuple[str, ...] = (
    "timestamp_iso",
    "tempo_decorrido_s",
    "fase",
    "epoca",
    "model_key",
    "nota",
    "cpu_model",
    "cpu_percent",
    "cpu_freq_mhz",
    "cpu_freq_max_mhz",
    "cpu_temp_c",
    "cpu_temp_source",
    "cpu_tdp_w",
    "cpu_power_limit_w",
    "cpu_power_w",
    "cpu_tdp_util_pct",
    "ram_total_gb",
    "ram_usada_gb",
    "ram_disponivel_gb",
    "ram_percent",
    "ram_processo_rss_gb",
    "commit_percent",
    "commit_used_gb",
    "commit_limit_gb",
    "gpu_name",
    "gpu_pstate",
    "gpu_util_pct",
    "gpu_mem_util_pct",
    "gpu_mem_used_mb",
    "gpu_mem_free_mb",
    "gpu_mem_total_mb",
    "gpu_power_w",
    "gpu_power_limit_w",
    "gpu_temp_c",
    "gpu_fan_pct",
    "gpu_clock_sm_mhz",
    "gpu_clock_mem_mhz",
    "gpu_throttle_sw_power",
    "gpu_throttle_hw_slowdown",
    "gpu_throttle_sw_thermal",
    "torch_cuda_allocated_mb",
    "torch_cuda_reserved_mb",
)


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip()
    if s in ("", "[N/A]", "N/A", "None", "[Not Supported]"):
        return None
    s = s.replace("%", "").replace("W", "").replace("MiB", "").replace("MHz", "").replace("C", "")
    try:
        return float(s)
    except ValueError:
        return None


def _safe_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if s in ("", "[N/A]", "N/A", "None"):
        return None
    return s


def _flag_active(raw: Any) -> Optional[int]:
    s = str(raw or "").strip().lower()
    if s in ("active", "yes", "true", "1"):
        return 1
    if s in ("not active", "no", "false", "0", "n/a", "[n/a]", ""):
        return 0 if s not in ("n/a", "[n/a]", "") else None
    return None


def cpu_spec_from_name(name: str | None) -> dict[str, Any]:
    text = str(name or "").lower()
    for key, spec in CPU_SPEC.items():
        if key in text:
            return dict(spec)
    return {}


def spec_from_cfg(cfg: Optional[Cfg]) -> dict[str, Any]:
    machine = (cfg or {}).get("_profile_machine") or {}
    detected = ((cfg or {}).get("_machine") or {}).get("cpu_model")
    out = cpu_spec_from_name(str(machine.get("cpu") or detected or ""))
    for src_key, dst_key in (
        ("cpu_tdp_w", "tdp_w"),
        ("cpu_power_limit_w", "power_limit_w"),
        ("cpu_base_mhz", "base_mhz"),
        ("cpu_boost_mhz", "boost_mhz"),
    ):
        if machine.get(src_key) is not None:
            out[dst_key] = float(machine[src_key])
    if machine.get("cpu"):
        out["label"] = str(machine["cpu"])
    mon = (cfg or {}).get("hardware_monitor") or {}
    out["interval_sec"] = float(mon.get("interval_sec") or 5)
    out["enabled"] = bool(mon.get("enabled", True))
    return out


def query_nvidia_smi(gpu_index: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                f"--query-gpu={NVIDIA_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="ignore",
        )
        parts = [p.strip() for p in raw.strip().splitlines()[0].split(",")]
        keys = [
            "gpu_name",
            "gpu_pstate",
            "gpu_temp_c",
            "gpu_fan_pct",
            "gpu_power_w",
            "gpu_power_limit_w",
            "gpu_util_pct",
            "gpu_mem_util_pct",
            "gpu_mem_used_mb",
            "gpu_mem_free_mb",
            "gpu_mem_total_mb",
            "gpu_clock_sm_mhz",
            "gpu_clock_mem_mhz",
            "gpu_throttle_sw_power",
            "gpu_throttle_hw_slowdown",
            "gpu_throttle_sw_thermal",
        ]
        for i, key in enumerate(keys):
            if i >= len(parts):
                break
            if key in ("gpu_name", "gpu_pstate"):
                out[key] = _safe_str(parts[i])
            elif key.startswith("gpu_throttle_"):
                out[key] = _flag_active(parts[i])
            else:
                out[key] = _safe_float(parts[i])
    except Exception:
        pass
    return out


def _torch_cuda_mem_mb(gpu_index: int = 0) -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {
        "torch_cuda_allocated_mb": None,
        "torch_cuda_reserved_mb": None,
    }
    try:
        import torch

        if not torch.cuda.is_available():
            return out
        out["torch_cuda_allocated_mb"] = round(torch.cuda.memory_allocated(gpu_index) / (1024**2), 2)
        out["torch_cuda_reserved_mb"] = round(torch.cuda.memory_reserved(gpu_index) / (1024**2), 2)
    except Exception:
        pass
    return out


def _windows_commit() -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {
        "commit_used_gb": None,
        "commit_limit_gb": None,
        "commit_percent": None,
    }
    if not platform.system().lower().startswith("win"):
        return out
    try:
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return out
        limit = float(stat.ullTotalPageFile)
        used = max(0.0, limit - float(stat.ullAvailPageFile))
        gb = 1024.0**3
        out["commit_used_gb"] = round(used / gb, 4)
        out["commit_limit_gb"] = round(limit / gb, 4)
        out["commit_percent"] = round(100.0 * used / limit, 2) if limit > 0 else None
    except Exception:
        pass
    return out


_LHM_STATE: dict[str, Any] = {"probed": False, "ok": False, "ns": None}


def _probe_lhm() -> None:
    if _LHM_STATE["probed"]:
        return
    _LHM_STATE["probed"] = True
    if not platform.system().lower().startswith("win"):
        return
    script = (
        "foreach ($ns in @('root/LibreHardwareMonitor','root/OpenHardwareMonitor')) {"
        " try { $n = (Get-CimInstance -Namespace $ns -ClassName Sensor -ErrorAction Stop |"
        "  Measure-Object).Count; if ($n -gt 0) { Write-Output $ns; break } }"
        " catch {} }"
    )
    try:
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", script],
            text=True,
            timeout=8,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="ignore",
        ).strip()
        if raw.startswith("root/"):
            _LHM_STATE["ok"] = True
            _LHM_STATE["ns"] = raw.splitlines()[0].strip()
    except Exception:
        pass


def _lhm_cpu() -> dict[str, Any]:
    """Temperatura / potência de encapsulamento se o LibreHardwareMonitor estiver a correr."""
    out: dict[str, Any] = {
        "cpu_temp_c": None,
        "cpu_temp_source": None,
        "cpu_power_w": None,
    }
    _probe_lhm()
    if not _LHM_STATE["ok"]:
        return out
    ns = _LHM_STATE["ns"]
    script = (
        f"Get-CimInstance -Namespace {ns} -ClassName Sensor |"
        " Where-Object { $_.SensorType -in @('Temperature','Power') } |"
        " Select-Object SensorType,Name,Value |"
        " ConvertTo-Json -Compress"
    )
    try:
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", script],
            text=True,
            timeout=8,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="ignore",
        ).strip()
        data = json.loads(raw) if raw else []
        if isinstance(data, dict):
            data = [data]
        temps: list[tuple[str, float]] = []
        powers: list[tuple[str, float]] = []
        for row in data:
            name = str(row.get("Name") or "")
            val = _safe_float(row.get("Value"))
            if val is None:
                continue
            st = str(row.get("SensorType") or "")
            low = name.lower()
            if st == "Temperature" and any(k in low for k in ("tdie", "tctl", "package", "cpu")):
                temps.append((name, val))
            if st == "Power" and any(k in low for k in ("package", "ppt", "cpu")):
                powers.append((name, val))
        if temps:
            # Prefer Tdie / Package sobre um núcleo isolado.
            temps.sort(key=lambda kv: (0 if any(k in kv[0].lower() for k in ("tdie", "package", "tctl")) else 1, kv[0]))
            out["cpu_temp_c"] = round(temps[0][1], 1)
            out["cpu_temp_source"] = f"lhm:{temps[0][0]}"
        if powers:
            powers.sort(key=lambda kv: (0 if "package" in kv[0].lower() or "ppt" in kv[0].lower() else 1, kv[0]))
            out["cpu_power_w"] = round(powers[0][1], 2)
    except Exception:
        pass
    return out


def _psutil_cpu_temp() -> dict[str, Any]:
    out: dict[str, Any] = {"cpu_temp_c": None, "cpu_temp_source": None}
    fn = getattr(psutil, "sensors_temperatures", None) if psutil else None
    if not callable(fn):
        return out
    try:
        sensors = fn() or {}
    except Exception:
        return out
    preferred = ("k10temp", "coretemp", "zenpower", "acpitz", "cpu_thermal")
    candidates: list[tuple[str, float]] = []
    for name, entries in sensors.items():
        for ent in entries or []:
            cur = getattr(ent, "current", None)
            if cur is None:
                continue
            candidates.append((f"psutil:{name}", float(cur)))
    if not candidates:
        return out
    ranked = [c for c in candidates if any(p in c[0].lower() for p in preferred)] or candidates
    out["cpu_temp_c"] = round(ranked[0][1], 1)
    out["cpu_temp_source"] = ranked[0][0]
    return out


def query_cpu(spec: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    spec = spec or {}
    row: dict[str, Any] = {
        "cpu_model": spec.get("label"),
        "cpu_percent": None,
        "cpu_freq_mhz": None,
        "cpu_freq_max_mhz": spec.get("boost_mhz") or spec.get("base_mhz"),
        "cpu_temp_c": None,
        "cpu_temp_source": None,
        "cpu_tdp_w": spec.get("tdp_w"),
        "cpu_power_limit_w": spec.get("power_limit_w") or spec.get("tdp_w"),
        "cpu_power_w": None,
        "cpu_tdp_util_pct": None,
    }
    if psutil:
        try:
            row["cpu_percent"] = round(float(psutil.cpu_percent(interval=None)), 2)
        except Exception:
            pass
        try:
            freq = psutil.cpu_freq()
            if freq is not None:
                if freq.current:
                    row["cpu_freq_mhz"] = round(float(freq.current), 1)
                if freq.max:
                    row["cpu_freq_max_mhz"] = round(float(freq.max), 1)
        except Exception:
            pass
    thermal = _psutil_cpu_temp()
    if thermal.get("cpu_temp_c") is None:
        thermal = _lhm_cpu()
    else:
        lhm = _lhm_cpu()
        if lhm.get("cpu_power_w") is not None:
            thermal["cpu_power_w"] = lhm["cpu_power_w"]
    row.update({k: v for k, v in thermal.items() if v is not None})
    power = row.get("cpu_power_w")
    tdp = row.get("cpu_tdp_w")
    if power is not None and tdp:
        row["cpu_tdp_util_pct"] = round(100.0 * float(power) / float(tdp), 1)
    return row


def query_ram() -> dict[str, Any]:
    row: dict[str, Any] = {
        "ram_total_gb": None,
        "ram_usada_gb": None,
        "ram_disponivel_gb": None,
        "ram_percent": None,
        "ram_processo_rss_gb": None,
    }
    if psutil:
        try:
            vm = psutil.virtual_memory()
            row["ram_total_gb"] = round(vm.total / (1024**3), 3)
            row["ram_usada_gb"] = round((vm.total - vm.available) / (1024**3), 3)
            row["ram_disponivel_gb"] = round(vm.available / (1024**3), 3)
            row["ram_percent"] = round(float(vm.percent), 2)
        except Exception:
            pass
        try:
            mi = psutil.Process().memory_info()
            row["ram_processo_rss_gb"] = round(mi.rss / (1024**3), 4)
        except Exception:
            pass
    row.update(_windows_commit())
    return row


def collect_sample(spec: Optional[dict[str, Any]] = None, gpu_index: int = 0) -> dict[str, Any]:
    row: dict[str, Any] = {}
    row.update(query_cpu(spec))
    row.update(query_ram())
    row.update(query_nvidia_smi(gpu_index))
    row.update(_torch_cuda_mem_mb(gpu_index))
    return row


class SystemHealthLogger:
    """Thread daemon: uma linha CSV a cada `interval_sec`, flush imediato."""

    def __init__(
        self,
        path: str | Path,
        *,
        interval_sec: float = 5.0,
        spec: Optional[dict[str, Any]] = None,
        model_key: Optional[str] = None,
        append: bool = False,
        enabled: bool = True,
    ):
        self.path = Path(path)
        self.interval_sec = max(1.0, float(interval_sec))
        self.spec = spec or {}
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._file = None
        self._writer: Optional[csv.DictWriter] = None
        self._n_rows = 0
        self.t0 = time.time()
        self._ctx: dict[str, Any] = {
            "fase": "idle",
            "epoca": None,
            "model_key": model_key,
            "nota": "",
        }
        self._append = bool(append) and self.path.is_file()

    def set_context(
        self,
        *,
        fase: Optional[str] = None,
        epoca: Optional[int] = None,
        model_key: Optional[str] = None,
        nota: Optional[str] = None,
    ) -> None:
        with self._lock:
            if fase is not None:
                self._ctx["fase"] = str(fase)
            if epoca is not None:
                self._ctx["epoca"] = int(epoca)
            if model_key is not None:
                self._ctx["model_key"] = str(model_key)
            if nota is not None:
                self._ctx["nota"] = str(nota)

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        if psutil:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self._append else "w"
        self._file = open(self.path, mode, newline="", encoding="utf-8-sig", buffering=1)
        self._writer = csv.DictWriter(self._file, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        if (not self._append) or self.path.stat().st_size == 0:
            self._writer.writeheader()
        self._file.flush()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="SystemHealthLogger", daemon=True)
        self._thread.start()
        self.sample(nota="start")

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_sec + 1.0))
            self._thread = None
        try:
            self.sample(nota="stop")
        except Exception:
            pass
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except Exception:
                pass
            self._file = None
            self._writer = None

    def sample(self, nota: Optional[str] = None) -> dict[str, Any]:
        if self._writer is None or self._file is None:
            return {}
        row = self._collect_row()
        if nota is not None:
            row["nota"] = nota
        with self._lock:
            self._writer.writerow(row)
            self._file.flush()
            try:
                os.fsync(self._file.fileno())
            except Exception:
                pass
            self._n_rows += 1
        return row

    @property
    def n_rows(self) -> int:
        return int(self._n_rows)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            try:
                self.sample()
            except Exception:
                pass

    def _collect_row(self) -> dict[str, Any]:
        with self._lock:
            ctx = dict(self._ctx)
        row: dict[str, Any] = {k: None for k in CSV_FIELDS}
        row.update(collect_sample(self.spec))
        row["timestamp_iso"] = datetime.now().isoformat(timespec="seconds")
        row["tempo_decorrido_s"] = round(time.time() - self.t0, 2)
        row["fase"] = ctx.get("fase")
        row["epoca"] = ctx.get("epoca")
        row["model_key"] = ctx.get("model_key")
        row["nota"] = ctx.get("nota") or ""
        return row


def _try_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def _numeric_series(df, col: str):
    if col not in df.columns:
        return None
    s = df[col]
    try:
        s = s.astype(float)
    except Exception:
        return None
    if not s.notna().any():
        return None
    return s


def _stats(series) -> Optional[dict[str, float]]:
    if series is None:
        return None
    s = series.dropna()
    if s.empty:
        return None
    return {
        "n": int(len(s)),
        "min": round(float(s.min()), 3),
        "mean": round(float(s.mean()), 3),
        "p95": round(float(s.quantile(0.95)), 3),
        "max": round(float(s.max()), 3),
        "last": round(float(s.iloc[-1]), 3),
    }


def summarize_csv(path: str | Path, spec: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    path = Path(path)
    import pandas as pd

    if not path.is_file():
        return {"ok": False, "csv": str(path), "reason": "missing"}
    df = pd.read_csv(path)
    if df.empty:
        return {"ok": False, "csv": str(path), "reason": "empty", "n_rows": 0}
    t = _numeric_series(df, "tempo_decorrido_s")
    duration_s = float(t.max() - t.min()) if t is not None and len(t) else 0.0
    power = _numeric_series(df, "gpu_power_w")
    gpu_wh = None
    if power is not None and duration_s > 0:
        gpu_wh = round(float(power.mean()) * (duration_s / 3600.0), 3)
    cpu_power = _numeric_series(df, "cpu_power_w")
    cpu_wh = None
    if cpu_power is not None and duration_s > 0:
        cpu_wh = round(float(cpu_power.mean()) * (duration_s / 3600.0), 3)
    metrics = {
        "gpu_util_pct": "Utilização GPU (%)",
        "gpu_mem_used_mb": "VRAM usada (MiB)",
        "gpu_power_w": "Potência GPU (W)",
        "gpu_temp_c": "Temperatura GPU (°C)",
        "gpu_clock_sm_mhz": "Clock SM (MHz)",
        "cpu_percent": "Utilização CPU (%)",
        "cpu_freq_mhz": "Clock CPU (MHz)",
        "cpu_temp_c": "Temperatura CPU (°C)",
        "cpu_power_w": "Potência CPU (W)",
        "cpu_tdp_util_pct": "CPU vs TDP (%)",
        "ram_percent": "RAM sistema (%)",
        "ram_usada_gb": "RAM usada (GB)",
        "ram_processo_rss_gb": "RAM processo (GB)",
        "commit_percent": "Commit Windows (%)",
    }
    stats = {k: _stats(_numeric_series(df, k)) for k in metrics}
    throttle = {}
    for col, label in (
        ("gpu_throttle_sw_power", "sw_power_cap"),
        ("gpu_throttle_hw_slowdown", "hw_slowdown"),
        ("gpu_throttle_sw_thermal", "sw_thermal"),
    ):
        s = _numeric_series(df, col)
        throttle[label] = int((s > 0).sum()) if s is not None else 0
    gpu_name = None
    if "gpu_name" in df.columns and df["gpu_name"].notna().any():
        gpu_name = str(df["gpu_name"].dropna().iloc[0])
    cpu_model = None
    if "cpu_model" in df.columns and df["cpu_model"].notna().any():
        cpu_model = str(df["cpu_model"].dropna().iloc[0])
    spec = spec or {}
    return {
        "ok": True,
        "csv": str(path),
        "n_rows": int(len(df)),
        "duration_s": round(duration_s, 1),
        "duration_min": round(duration_s / 60.0, 2),
        "gpu_name": gpu_name,
        "cpu_model": cpu_model or spec.get("label"),
        "cpu_tdp_w": spec.get("tdp_w"),
        "cpu_power_limit_w": spec.get("power_limit_w"),
        "gpu_energy_wh": gpu_wh,
        "cpu_energy_wh": cpu_wh,
        "throttle_hits": throttle,
        "stats": {k: v for k, v in stats.items() if v},
        "labels": metrics,
        "cpu_temp_available": bool(stats.get("cpu_temp_c")),
        "cpu_power_available": bool(stats.get("cpu_power_w")),
    }


def plot_machine(path: str | Path, out_png: str | Path, title: str = "") -> Optional[Path]:
    path = Path(path)
    out_png = Path(out_png)
    plt = _try_pyplot()
    if plt is None or not path.is_file():
        return None
    import pandas as pd

    df = pd.read_csv(path)
    if len(df) < 2:
        return None
    t = _numeric_series(df, "tempo_decorrido_s")
    if t is None:
        return None
    t_min = t / 60.0
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.2))

    def _line(ax, col, ylabel, subject, color):
        s = _numeric_series(df, col)
        ax.set_xlabel("Tempo (min)")
        ax.set_ylabel(ylabel)
        ax.set_title(subject)
        ax.grid(True, alpha=0.3)
        if s is None:
            ax.text(0.5, 0.5, "sem dados", ha="center", va="center", transform=ax.transAxes)
            return
        ax.plot(t_min, s, color=color, lw=1.4)

    _line(axes[0, 0], "gpu_util_pct", "Utilização GPU (%)", "Utilização GPU", "tab:purple")
    mem = _numeric_series(df, "gpu_mem_used_mb")
    axes[0, 1].set_xlabel("Tempo (min)")
    axes[0, 1].set_ylabel("VRAM (GB)")
    axes[0, 1].set_title("VRAM usada")
    axes[0, 1].grid(True, alpha=0.3)
    if mem is not None:
        axes[0, 1].plot(t_min, mem / 1024.0, color="tab:green", lw=1.4)
    else:
        axes[0, 1].text(0.5, 0.5, "sem dados", ha="center", va="center", transform=axes[0, 1].transAxes)
    _line(axes[0, 2], "gpu_power_w", "Potência GPU (W)", "Potência GPU (nvidia-smi)", "tab:red")
    _line(axes[1, 0], "cpu_percent", "Utilização CPU (%)", "Utilização CPU", "tab:blue")
    _line(axes[1, 1], "cpu_freq_mhz", "Clock CPU (MHz)", "Clock CPU", "tab:olive")
    _line(axes[1, 2], "ram_percent", "RAM sistema (%)", "RAM do sistema", "tab:orange")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_png


def write_report(summary: dict[str, Any], out_md: str | Path) -> Path:
    out_md = Path(out_md)
    lines = [
        "# Relatório de máquina no treino",
        "",
        f"- GPU: {summary.get('gpu_name') or '—'}",
        f"- CPU: {summary.get('cpu_model') or '—'}",
        f"- Duração amostrada: {summary.get('duration_min')} min ({summary.get('n_rows')} linhas)",
        f"- TDP de placa da CPU: {summary.get('cpu_tdp_w')} W"
        + (f" (teto PPT/MTP {summary.get('cpu_power_limit_w')} W)" if summary.get("cpu_power_limit_w") else ""),
        f"- Energia GPU estimada: {summary.get('gpu_energy_wh')} Wh (média de `power.draw` × tempo)",
        f"- Energia CPU estimada: {summary.get('cpu_energy_wh') if summary.get('cpu_energy_wh') is not None else 'N/A (sem sensor de encapsulamento)'}",
        "",
        "| Sensor | n | mín | média | p95 | máx |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = summary.get("labels") or {}
    for key, st in (summary.get("stats") or {}).items():
        if not st:
            continue
        lines.append(
            f"| {labels.get(key, key)} | {st['n']} | {st['min']} | {st['mean']} | {st['p95']} | {st['max']} |"
        )
    thr = summary.get("throttle_hits") or {}
    lines += [
        "",
        "## Throttle GPU (`clocks_throttle_reasons`)",
        f"- sw_power_cap ativo em {thr.get('sw_power_cap', 0)} amostras",
        f"- hw_slowdown ativo em {thr.get('hw_slowdown', 0)} amostras",
        f"- sw_thermal ativo em {thr.get('sw_thermal', 0)} amostras",
        "",
        "## Notas",
        "- `utilization.memory` é ocupação do controlador GDDR, não da VRAM. VRAM = `memory.used`.",
        "- TDP é valor de placa (datasheet), não potência instantânea. Potência viva da CPU só aparece se o LibreHardwareMonitor / sensores do kernel estiverem disponíveis.",
        "- Temperatura de CPU no Windows costuma vir `N/A` sem LHM; a da GPU vem do nvidia-smi.",
        f"- CSV: `{summary.get('csv')}`",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def export_run_hardware(
    csv_path: str | Path,
    out_dir: str | Path,
    *,
    title: str,
    spec: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figuras"
    summary = summarize_csv(csv_path, spec=spec)
    summary["title"] = title
    png = plot_machine(csv_path, fig_dir / FIG_NAME, title=title)
    if png:
        summary["fig"] = str(png)
    md = write_report(summary, out_dir / REPORT_NAME)
    summary["report_md"] = str(md)
    dest = out_dir / SUMMARY_NAME
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    summary["summary_json"] = str(dest)
    return summary


def load_run_hardware(out_dir: str | Path) -> dict[str, Any]:
    p = Path(out_dir) / SUMMARY_NAME
    if not p.is_file():
        csv = Path(out_dir) / CSV_NAME
        if csv.is_file():
            return {"ok": True, "csv": str(csv), "fig": str(Path(out_dir) / "figuras" / FIG_NAME) if (Path(out_dir) / "figuras" / FIG_NAME).is_file() else None}
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def attach_hw_to_result(result: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    hw = load_run_hardware(out_dir)
    if not hw:
        return result
    result["hw_summary"] = hw
    if hw.get("csv"):
        result["hw_csv"] = hw["csv"]
    if hw.get("fig") and Path(hw["fig"]).is_file():
        figs = list(result.get("panel_figs") or [])
        if hw["fig"] not in figs:
            figs.append(hw["fig"])
        result["panel_figs"] = figs
        result["hw_fig"] = hw["fig"]
    if hw.get("report_md"):
        result["hw_report_md"] = hw["report_md"]
    return result


class TrainingHwMonitor:
    """Liga/desliga o logger em volta de um `fit()`."""

    def __init__(self, cfg: Cfg, out_dir: Path, model_key: str, *, resume: bool = False):
        spec = spec_from_cfg(cfg)
        self.spec = spec
        self.out_dir = Path(out_dir)
        self.csv_path = self.out_dir / CSV_NAME
        self.model_key = model_key
        self.enabled = bool(spec.get("enabled", True))
        self.logger: Optional[SystemHealthLogger] = None
        self._resume = bool(resume)

    def __enter__(self) -> "TrainingHwMonitor":
        if not self.enabled:
            return self
        self.logger = SystemHealthLogger(
            self.csv_path,
            interval_sec=float(self.spec.get("interval_sec") or 5),
            spec=self.spec,
            model_key=self.model_key,
            append=self._resume and self.csv_path.is_file(),
            enabled=True,
        )
        self.logger.start()
        return self

    def set_context(self, **kwargs: Any) -> None:
        if self.logger is not None:
            self.logger.set_context(**kwargs)

    def sample(self, nota: Optional[str] = None) -> None:
        if self.logger is not None:
            self.logger.sample(nota=nota)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.logger is not None:
            try:
                self.logger.stop()
            except Exception:
                pass
            try:
                export_run_hardware(
                    self.csv_path,
                    self.out_dir,
                    title=f"{self.model_key} — máquina no treino",
                    spec=self.spec,
                )
            except Exception as err:
                print(f"[{self.model_key}] hardware: não gerou relatório ({err})")
        return None


def collect_hw_figs(stage_out: dict) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []

    def _from_row(label: str, row: dict | None) -> None:
        if not isinstance(row, dict):
            return
        p = row.get("hw_fig") or (row.get("hw_summary") or {}).get("fig")
        if p and Path(p).is_file():
            items.append((label, str(p)))

    models = stage_out.get("models")
    if isinstance(models, dict):
        for mk, row in models.items():
            folds = row.get("folds") if isinstance(row, dict) else None
            if isinstance(folds, dict):
                for fi, r in sorted(folds.items(), key=lambda kv: int(kv[0])):
                    _from_row(f"{mk} · fold {fi} · máquina", r)
            else:
                _from_row(f"{mk} · máquina", row)
    folds = stage_out.get("folds")
    if isinstance(folds, dict):
        mk = str(stage_out.get("model_key") or "probe")
        for fi, r in sorted(folds.items(), key=lambda kv: int(kv[0])):
            _from_row(f"{mk} · fold {fi} · máquina", r)
    _from_row("máquina", stage_out)
    stage_fig = (stage_out.get("hw_stage") or {}).get("fig")
    if stage_fig and Path(stage_fig).is_file():
        items.append(("máquina · etapa", str(stage_fig)))
    seen = set()
    uniq = []
    for t, p in items:
        if p not in seen:
            seen.add(p)
            uniq.append((t, p))
    return uniq


def format_hw_markdown(stage_out: dict) -> str:
    """Tabela curta para o notebook / laudo."""
    rows: list[dict[str, Any]] = []

    def _add(label: str, row: dict | None) -> None:
        if not isinstance(row, dict):
            return
        hw = row.get("hw_summary") or {}
        if not hw:
            return
        st = hw.get("stats") or {}
        def g(key, field="mean"):
            blob = st.get(key) or {}
            return blob.get(field)
        rows.append(
            {
                "run": label,
                "min": hw.get("duration_min"),
                "gpu_util": g("gpu_util_pct"),
                "vram_mb": g("gpu_mem_used_mb"),
                "gpu_w": g("gpu_power_w"),
                "gpu_c": g("gpu_temp_c"),
                "cpu": g("cpu_percent"),
                "cpu_mhz": g("cpu_freq_mhz"),
                "cpu_c": g("cpu_temp_c"),
                "ram": g("ram_percent"),
                "gpu_wh": hw.get("gpu_energy_wh"),
            }
        )

    models = stage_out.get("models")
    if isinstance(models, dict):
        for mk, row in models.items():
            folds = row.get("folds") if isinstance(row, dict) else None
            if isinstance(folds, dict):
                for fi, r in sorted(folds.items(), key=lambda kv: int(kv[0])):
                    _add(f"{mk} fold{fi}", r)
            else:
                _add(str(mk), row)
    folds = stage_out.get("folds")
    if isinstance(folds, dict):
        mk = str(stage_out.get("model_key") or "probe")
        for fi, r in sorted(folds.items(), key=lambda kv: int(kv[0])):
            _add(f"{mk} fold{fi}", r)
    if not rows and stage_out.get("hw_summary"):
        _add(str(stage_out.get("model_key") or "run"), stage_out)
    if not rows:
        return "_Sem CSV de hardware nesta etapa (treino ainda não amostrado, ou folds reutilizados de uma corrida anterior sem logger)._"
    header = (
        "| Run | min | GPU % | VRAM MiB | GPU W | GPU °C | CPU % | CPU MHz | CPU °C | RAM % | GPU Wh |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    body = []
    for r in rows:
        def f(v):
            return "—" if v is None else v
        body.append(
            f"| {r['run']} | {f(r['min'])} | {f(r['gpu_util'])} | {f(r['vram_mb'])} | {f(r['gpu_w'])} | "
            f"{f(r['gpu_c'])} | {f(r['cpu'])} | {f(r['cpu_mhz'])} | {f(r['cpu_c'])} | {f(r['ram'])} | {f(r['gpu_wh'])} |"
        )
    note = (
        "\n\nMédias das amostras nvidia-smi + psutil. CPU °C / potência de encapsulamento "
        "só aparecem com LibreHardwareMonitor (Windows) ou sensores do kernel (Linux). "
        "TDP é valor de placa."
    )
    return header + "\n" + "\n".join(body) + note


def aggregate_stage_hardware(
    *,
    csv_paths: list[Path],
    dest_dir: Path,
    stage: str,
    spec: Optional[dict[str, Any]] = None,
    title: str,
) -> dict[str, Any]:
    """Junta os CSVs da etapa num relatório em `results/relatorios/`."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in csv_paths if p.is_file()]
    payload: dict[str, Any] = {
        "ok": bool(existing),
        "stage": stage,
        "n_csvs": len(existing),
        "csvs": [str(p) for p in existing],
    }
    if not existing:
        dest = dest_dir / f"hardware_{stage}.json"
        dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        payload["summary_json"] = str(dest)
        return payload
    import pandas as pd

    frames = []
    for p in existing:
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if df.empty:
            continue
        df["source_csv"] = str(p)
        frames.append(df)
    if not frames:
        payload["ok"] = False
        return payload
    merged = pd.concat(frames, ignore_index=True)
    merged_csv = dest_dir / f"hardware_{stage}.csv"
    merged.to_csv(merged_csv, index=False, encoding="utf-8-sig")
    summary = summarize_csv(merged_csv, spec=spec)
    summary["stage"] = stage
    summary["n_csvs"] = len(existing)
    png = plot_machine(merged_csv, dest_dir / f"hardware_{stage}.png", title=title)
    if png:
        summary["fig"] = str(png)
    md = write_report(summary, dest_dir / f"hardware_{stage}.md")
    summary["report_md"] = str(md)
    dest = dest_dir / f"hardware_{stage}.json"
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    summary["summary_json"] = str(dest)
    return summary


def collect_csv_paths(stage_out: dict) -> list[Path]:
    found: list[Path] = []

    def _add(row: dict | None) -> None:
        if not isinstance(row, dict):
            return
        p = row.get("hw_csv") or (row.get("hw_summary") or {}).get("csv")
        if p:
            found.append(Path(p))

    models = stage_out.get("models")
    if isinstance(models, dict):
        for row in models.values():
            folds = row.get("folds") if isinstance(row, dict) else None
            if isinstance(folds, dict):
                for r in folds.values():
                    _add(r)
            else:
                _add(row)
    folds = stage_out.get("folds")
    if isinstance(folds, dict):
        for r in folds.values():
            _add(r)
    _add(stage_out)
    uniq, seen = [], set()
    for p in found:
        s = str(p)
        if s not in seen:
            seen.add(s)
            uniq.append(p)
    return uniq
