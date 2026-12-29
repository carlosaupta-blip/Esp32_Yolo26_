#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sondeo compartido de GPU NVIDIA / CUDA mediante `nvidia-smi`.

Lo usan el instalador (`instalar_dependencias.py`) y el motor
(`moondream_engine.py`) para no duplicar la deteccion de GPU, driver y version
de CUDA reportada por `nvidia-smi`. No importa `torch`: tambien sirve antes de
instalar PyTorch.

Nota sobre CUDA 13.x: `nvidia-smi` reporta la version maxima de CUDA que soporta
el driver (por ejemplo `13.3`). PyTorch 2.11.0 solo publica wheels `cu126`,
`cu128` y `cu130`; por la compatibilidad de version menor de CUDA, un driver
13.3 puede ejecutar la build `cu130` (misma familia mayor 13). Por eso el indice
recomendado para cualquier driver `>= 13.0` es `cu130`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

SMI_CACHE_TTL_SECONDS = 60.0
SMI_TIMEOUT_SECONDS = 15.0

_DRIVER_RE = re.compile(r"Driver Version:\s*([0-9][0-9.]*)")
_CUDA_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+)\.([0-9]+)")
_VERSION_RE = re.compile(r"([0-9]+)(?:\.([0-9]+))?")


@dataclass
class NvidiaSmiInfo:
    """Resultado de sondear `nvidia-smi` (puede indicar ausencia o error)."""

    exe: Optional[str] = None
    gpus: list[str] = field(default_factory=list)
    total_memory_mb: Optional[int] = None
    driver_version: Optional[str] = None
    cuda_version: Optional[tuple[int, int]] = None
    cuda_version_raw: Optional[str] = None
    error: Optional[str] = None

    @property
    def gpu_detected(self) -> bool:
        return bool(self.gpus) or self.cuda_version is not None

    @property
    def display_name(self) -> str:
        unique = list(dict.fromkeys(n for n in self.gpus if n))
        return ", ".join(unique) if unique else "GPU NVIDIA"

    def to_dict(self) -> dict[str, object]:
        return {
            "exe": self.exe,
            "gpus": list(self.gpus),
            "total_memory_mb": self.total_memory_mb,
            "driver_version": self.driver_version,
            "cuda_version": list(self.cuda_version) if self.cuda_version else None,
            "cuda_version_raw": self.cuda_version_raw,
            "error": self.error,
        }


def find_nvidia_smi() -> Optional[str]:
    """Localiza `nvidia-smi` en PATH o en las rutas tipicas de Windows/Linux."""
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidates = [
            Path(system_root) / "System32" / "nvidia-smi.exe",
            # Procesos de 32 bits en Windows de 64 bits.
            Path(system_root) / "Sysnative" / "nvidia-smi.exe",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi"),
        ]
    else:
        candidates = [
            Path("/usr/bin/nvidia-smi"),
            Path("/usr/local/nvidia/bin/nvidia-smi"),
            Path("/usr/local/bin/nvidia-smi"),
        ]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def parse_nvidia_smi_full(text: str) -> tuple[Optional[tuple[int, int]], Optional[str], Optional[str]]:
    """Extrae (cuda_version, cuda_version_raw, driver_version) de la salida completa."""
    if not text:
        return None, None, None
    cuda_version: Optional[tuple[int, int]] = None
    cuda_raw: Optional[str] = None
    match = _CUDA_RE.search(text)
    if match:
        cuda_version = (int(match.group(1)), int(match.group(2)))
        cuda_raw = f"{match.group(1)}.{match.group(2)}"
    driver: Optional[str] = None
    driver_match = _DRIVER_RE.search(text)
    if driver_match:
        driver = driver_match.group(1)
    return cuda_version, cuda_raw, driver


def parse_nvidia_smi_query(text: str) -> tuple[list[str], Optional[int], Optional[str]]:
    """Parsea la salida CSV de `--query-gpu=name,memory.total,driver_version`."""
    names: list[str] = []
    total_mb: Optional[int] = None
    driver: Optional[str] = None
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if parts and parts[0]:
            names.append(parts[0])
        if len(parts) >= 2 and total_mb is None:
            try:
                total_mb = int(float(parts[1]))
            except ValueError:
                pass
        if len(parts) >= 3 and not driver and parts[2]:
            driver = parts[2]
    return names, total_mb, driver


def parse_version(text: Optional[str]) -> Optional[tuple[int, int]]:
    """Convierte '13.0' / '13.3.1' en (13, 0) / (13, 3); None si no hay version."""
    if not text:
        return None
    match = _VERSION_RE.search(str(text))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def choose_cuda_tag(cuda_version: Optional[tuple[int, int]]) -> Optional[str]:
    """Indice CUDA de PyTorch segun la version de CUDA del driver.

    - >= 13.0 (incluye 13.3): `cu130` (torch 2.11.0 solo tiene wheels cu130 en
      la familia 13; compatible por version menor dentro de CUDA 13.x).
    - >= 12.8: `cu128`.
    - >= 12.1: `cu126` (tambien si no se pudo leer la version del driver).
    - Anterior a 12.1: None (no hay wheel compatible para torch 2.11.0).
    """
    if cuda_version is None:
        return "cu126"
    if cuda_version >= (13, 0):
        return "cu130"
    if cuda_version >= (12, 8):
        return "cu128"
    if cuda_version >= (12, 1):
        return "cu126"
    return None


def _run_capture(cmd: list[str], timeout: float = SMI_TIMEOUT_SECONDS) -> tuple[int, str, str]:
    kwargs: dict[str, object] = {}
    if os.name == "nt":
        # Evita abrir una consola al invocar nvidia-smi desde el servidor web.
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            **kwargs,
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except Exception as exc:
        return -1, "", f"{type(exc).__name__}: {exc}"


_cache_lock = threading.Lock()
_cache_info: Optional[NvidiaSmiInfo] = None
_cache_time: float = 0.0


def clear_cache() -> None:
    """Invalida la cache de `detect_nvidia_smi` (util en pruebas)."""
    global _cache_info, _cache_time
    with _cache_lock:
        _cache_info = None
        _cache_time = 0.0


def _detect_nvidia_smi_uncached() -> NvidiaSmiInfo:
    exe = find_nvidia_smi()
    if exe is None:
        return NvidiaSmiInfo(exe=None, error="nvidia-smi no encontrado")

    errors: list[str] = []
    cuda_version: Optional[tuple[int, int]] = None
    cuda_raw: Optional[str] = None
    driver: Optional[str] = None

    rc, out, err = _run_capture([exe])
    combined = (out or "") + "\n" + (err or "")
    cuda_version, cuda_raw, driver = parse_nvidia_smi_full(combined)
    if rc != 0 and cuda_version is None and not combined.strip():
        errors.append(f"nvidia-smi devolvio codigo {rc}")

    names: list[str] = []
    total_mb: Optional[int] = None
    rc_q, out_q, err_q = _run_capture(
        [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]
    )
    if rc_q == 0:
        names, total_mb, query_driver = parse_nvidia_smi_query(out_q)
        if not driver and query_driver:
            driver = query_driver
    else:
        detail = (err_q or out_q or "").strip().splitlines()
        if detail:
            errors.append(detail[0][:200])
        elif rc_q == -1:
            errors.append("no se pudo ejecutar nvidia-smi")

    if not names and cuda_version is None:
        message = "; ".join(errors) if errors else "nvidia-smi no reporto GPU ni version de CUDA"
        return NvidiaSmiInfo(exe=exe, error=message)
    if not names:
        names = ["GPU NVIDIA"]
    return NvidiaSmiInfo(
        exe=exe,
        gpus=names,
        total_memory_mb=total_mb,
        driver_version=driver,
        cuda_version=cuda_version,
        cuda_version_raw=cuda_raw,
        error="; ".join(errors) if errors else None,
    )


def detect_nvidia_smi(force: bool = False) -> NvidiaSmiInfo:
    """Devuelve informacion de `nvidia-smi` con cache corta (60 s por defecto)."""
    global _cache_info, _cache_time
    now = time.monotonic()
    with _cache_lock:
        if not force and _cache_info is not None and (now - _cache_time) < SMI_CACHE_TTL_SECONDS:
            cached = _cache_info
            return replace(cached, gpus=list(cached.gpus))
    info = _detect_nvidia_smi_uncached()
    with _cache_lock:
        _cache_info = info
        _cache_time = time.monotonic()
    return replace(info, gpus=list(info.gpus))
