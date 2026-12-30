#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Motor central de inferencia local de Moondream2 (2025-06-21) + adaptador LoRA.

Lo usan tanto la CLI (infer_moondream2.py) como la interfaz web (web_moondream2.py).

Puntos clave:
- El modelo base oficial (vikhyatk/moondream2 @ 2025-06-21) se descarga una sola
  vez (solo archivos necesarios, sin los GGUF) a una carpeta local.
- Los pesos se cargan directamente desde model.safetensors al dispositivo
  destino (CPU o GPU CUDA) tensor por tensor, sin duplicar los ~3.85 GB en RAM.
- En GPU NVIDIA se usa bfloat16 si la GPU es Ampere o superior (sm_80+) y
  float16 en GPUs anteriores (por ejemplo T4). En CPU se usa bfloat16.
- El adaptador LoRA PEFT se carga una vez sobre el modelo base; la comparacion
  contra el modelo base sin adaptador se hace con `disable_adapter()` sin
  recargar nada.
- `MoondreamEngine` carga el modelo una unica vez y permite multiples
  inferencias seguidas (modo interactivo de la CLI, servidor web, etc.).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import importlib.machinery
import importlib.metadata as importlib_metadata
import importlib.util
import io
import json
import os
import platform
import random
import shutil
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cuda_probe

MODEL_ID = "vikhyatk/moondream2"
MODEL_REVISION = "2025-06-21"
# Marca que deja la celda de fusion del notebook QLoRA en la carpeta del modelo denso.
MERGED_MARKER_NAME = "moondream2_merge_info.json"

DEFAULT_PROMPT = "Describe la imagen."
DEFAULT_MAX_TOKENS = 64
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 0.3
DEFAULT_SEED = 42

# ~3.85 GB de pesos + archivos de codigo/tokenizer + margen de seguridad.
REQUIRED_DOWNLOAD_BYTES = 4_150_000_000
# Pesos bf16 (~3.85 GB) + caches KV (~0.4 GB) + activaciones/overhead.
MIN_AVAILABLE_RAM_WARN = 5_200_000_000
# En GPU se recomienda algo mas de VRAM por el contexto y las activaciones.
MIN_GPU_VRAM_WARN = int(5.5 * (1024 ** 3))

# Solo lo necesario del repo: evita descargar los GGUF (~3.75 GB extra).
MODEL_ALLOW_PATTERNS = [
    "*.py",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
]

REQUIRED_MODEL_FILES = (
    "config.json",
    "hf_moondream.py",
    "config.py",
    "moondream.py",
    "text.py",
    "vision.py",
    "layers.py",
    "lora.py",
    "rope.py",
    "region.py",
    "utils.py",
    "image_crops.py",
    "model.safetensors",
)

torch: Any = None
_np: Any = None

try:
    import numpy as _np  # noqa: F401  (lo usa el codigo remoto de Moondream)
    import tokenizers as _tokenizers  # noqa: F401
    import torch
    import transformers as _transformers  # noqa: F401
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from PIL import Image, ImageOps
    from safetensors import safe_open

    IMPORT_ERROR: Optional[BaseException] = None
except Exception as _exc:  # se informa con un mensaje claro al ejecutar
    IMPORT_ERROR = _exc


class DependencyError(RuntimeError):
    """Falta alguna dependencia de Python para cargar/ejecutar el modelo."""


def check_dependencies() -> None:
    """Lanza DependencyError con detalle si no se pudieron importar las librerias."""
    if IMPORT_ERROR is not None or torch is None:
        detail = f"{type(IMPORT_ERROR).__name__}: {IMPORT_ERROR}" if IMPORT_ERROR is not None else "import fallido"
        raise DependencyError(f"Faltan dependencias de Python para Moondream2 ({detail}).")


def _require_runtime() -> None:
    check_dependencies()


# ---------------------------------------------------------------------------
# Utilidades del sistema
# ---------------------------------------------------------------------------
def default_model_dir() -> Path:
    """Carpeta local del snapshot base (se mantiene la ruta usada antes para reutilizarla)."""
    revision = MODEL_REVISION.replace("-", "_")
    return Path.home() / ".cache" / "moondream2_cpu" / f"moondream2_{revision}"


def read_merged_model_info(model_dir: Optional[str | Path]) -> Optional[dict[str, Any]]:
    """Devuelve la marca de un modelo fusionado QLoRA -> denso si existe y es valida."""
    if not model_dir:
        return None
    marker = Path(model_dir).expanduser() / MERGED_MARKER_NAME
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and data.get("merged") is True:
        return data
    return None


def available_memory_bytes() -> tuple[Optional[int], Optional[int]]:
    """Devuelve (RAM libre, RAM total) en bytes, o (None, None) si no se puede saber."""
    try:
        if os.name == "nt":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys), int(status.ullTotalPhys)
        elif Path("/proc/meminfo").is_file():
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1]) * 1024
            if "MemAvailable" in info and "MemTotal" in info:
                return info["MemAvailable"], info["MemTotal"]
    except Exception:
        pass
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except Exception:
        return None, None


def pkg_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except Exception:
        return None


def versions_dict() -> dict[str, Optional[str]]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": pkg_version("torch"),
        "transformers": pkg_version("transformers"),
        "peft": pkg_version("peft"),
        "accelerate": pkg_version("accelerate"),
        "tokenizers": pkg_version("tokenizers"),
        "safetensors": pkg_version("safetensors"),
        "huggingface-hub": pkg_version("huggingface-hub"),
        "pillow": pkg_version("pillow"),
        "numpy": pkg_version("numpy"),
        "fastapi": pkg_version("fastapi"),
        "uvicorn": pkg_version("uvicorn"),
        "python-multipart": pkg_version("python-multipart"),
    }


def _torch_module() -> Any:
    return torch if torch is not None else None


def torch_cuda_build_version() -> Optional[str]:
    """Version de CUDA con la que se compilo torch (p. ej. '13.0'), o None si es CPU."""
    torch_mod = _torch_module()
    if torch_mod is None:
        return None
    try:
        value = getattr(getattr(torch_mod, "version", None), "cuda", None)
    except Exception:
        value = None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _torch_version_label() -> Optional[str]:
    if torch is not None:
        try:
            return str(torch.__version__)
        except Exception:
            pass
    return pkg_version("torch")


def _install_command_hint(*extra: str) -> str:
    parts = [f'"{sys.executable}"', f'"{SCRIPT_DIR / "instalar_dependencias.py"}"']
    parts.extend(str(item) for item in extra if item)
    return "Ejecuta: " + " ".join(parts)


def cuda_status() -> dict[str, Any]:
    """Estado detallado de CUDA: build de torch, GPU activa y driver/nvidia-smi.

    La deteccion de disponibilidad es la de PyTorch (`torch.cuda.is_available()`),
    independiente de la version exacta de CUDA del driver: si torch puede usar
    la GPU, `available` es True y `auto` ejecuta en CUDA. Cuando no esta
    disponible se incluyen `reason` y `hint` con el diagnostico y el comando
    sugerido. Nunca lanza excepcion.
    """
    torch_mod = _torch_module()
    torch_version = _torch_version_label()
    torch_cuda_version = torch_cuda_build_version()
    is_cuda_build = torch_cuda_version is not None
    smi = cuda_probe.detect_nvidia_smi()

    available = False
    device_count = 0
    torch_error: Optional[str] = None
    gpu: Optional[dict[str, Any]] = None

    if torch_mod is not None:
        try:
            available = bool(torch_mod.cuda.is_available())
        except Exception as exc:
            available = False
            torch_error = f"{type(exc).__name__}: {exc}"
        if available:
            try:
                device_count = int(torch_mod.cuda.device_count())
            except Exception as exc:
                device_count = 0
                torch_error = f"{type(exc).__name__}: {exc}"
            try:
                index = torch_mod.cuda.current_device()
                props = torch_mod.cuda.get_device_properties(index)
                capability: Optional[list[int]] = None
                try:
                    major, minor = torch_mod.cuda.get_device_capability(index)
                    capability = [int(major), int(minor)]
                except Exception:
                    capability = None
                gpu = {
                    "name": str(props.name),
                    "vram_bytes": int(props.total_memory),
                    "compute_capability": capability,
                }
            except Exception as exc:
                if torch_error is None:
                    torch_error = f"{type(exc).__name__}: {exc}"

    recommended_tag: Optional[str] = None
    if smi.gpu_detected:
        recommended_tag = cuda_probe.choose_cuda_tag(smi.cuda_version)

    reason: Optional[str] = None
    hint: Optional[str] = None
    if available:
        reason = None
        hint = None
    elif torch_mod is None:
        detail = f" ({type(IMPORT_ERROR).__name__}: {IMPORT_ERROR})" if IMPORT_ERROR is not None else ""
        reason = f"No se pudo importar torch{detail}."
        hint = _install_command_hint("--cuda" if smi.gpu_detected else "")
    elif not is_cuda_build:
        if smi.gpu_detected:
            reason = (
                f"torch {torch_version} instalado es una compilacion CPU (sin CUDA); nvidia-smi detecta "
                f"{smi.display_name} (driver {smi.driver_version or 'desconocido'}, "
                f"CUDA {smi.cuda_version_raw or 'desconocida'})."
            )
        else:
            reason = (
                f"torch {torch_version} instalado es una compilacion CPU (sin CUDA) "
                "y no se detecta GPU NVIDIA."
            )
        hint = _install_command_hint("--cuda" if smi.gpu_detected else "")
    elif smi.gpu_detected:
        driver_tuple = smi.cuda_version
        runtime_tuple = cuda_probe.parse_version(torch_cuda_version)
        if driver_tuple is not None and runtime_tuple is not None and driver_tuple < runtime_tuple:
            reason = (
                f"El driver NVIDIA reporta CUDA {smi.cuda_version_raw}, pero torch {torch_version} esta "
                f"compilado con CUDA {torch_cuda_version}; el driver es anterior a lo que requiere torch."
            )
            hint = "Actualiza el driver NVIDIA. " + _install_command_hint()
        else:
            extra = f" ({torch_error})" if torch_error else ""
            reason = (
                f"torch {torch_version} esta compilado con CUDA {torch_cuda_version} y nvidia-smi detecta "
                f"{smi.display_name} (driver {smi.driver_version or 'desconocido'}, "
                f"CUDA {smi.cuda_version_raw or 'desconocida'}), pero torch.cuda.is_available() "
                f"devolvio False{extra}."
            )
            hint = (
                "Reinicia la terminal, cierra apps que usen la GPU y verifica el driver NVIDIA. "
                + _install_command_hint("--cuda")
            )
    else:
        detail = f" ({smi.error})" if smi.error and smi.error != "nvidia-smi no encontrado" else ""
        reason = (
            f"torch {torch_version} esta compilado con CUDA {torch_cuda_version}, pero no se detecto "
            f"GPU NVIDIA (nvidia-smi no disponible o sin GPU){detail}."
        )
        hint = "Instala o actualiza el driver NVIDIA o usa --device cpu. " + _install_command_hint()

    return {
        "available": available,
        "detected": bool(available or smi.gpu_detected),
        "torch_version": torch_version,
        "torch_cuda_version": torch_cuda_version,
        "torch_is_cuda_build": is_cuda_build,
        "torch_error": torch_error,
        "device_count": device_count,
        "gpu": gpu,
        "driver_version": smi.driver_version,
        "driver_cuda_version": smi.cuda_version_raw,
        "nvidia_smi": smi.exe,
        "nvidia_smi_gpus": list(smi.gpus),
        "nvidia_smi_error": smi.error,
        "recommended_cuda_tag": recommended_tag,
        "reason": reason,
        "hint": hint,
    }


def _nearest_existing_dir(path: Path) -> Path:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return probe


def _dir_size_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for filename in files:
            try:
                total += (Path(root) / filename).stat().st_size
            except OSError:
                pass
    return total


# ---------------------------------------------------------------------------
# Seleccion de dispositivo / dtype
# ---------------------------------------------------------------------------
def _dtype_from_name(name: str) -> "torch.dtype":
    _require_runtime()
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    raise ValueError(f"dtype no soportado: {name!r}")


@dataclass
class DeviceInfo:
    device: str  # "cpu" | "cuda"
    dtype_name: str  # "bfloat16" | "float16"
    gpu_name: Optional[str] = None
    vram_bytes: Optional[int] = None
    compute_capability: Optional[tuple[int, int]] = None
    warnings: list[str] = field(default_factory=list)

    @property
    def is_cuda(self) -> bool:
        return self.device == "cuda"

    @property
    def dtype(self) -> "torch.dtype":
        return _dtype_from_name(self.dtype_name)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"device": self.device, "dtype": self.dtype_name}
        if self.is_cuda:
            data["gpu_name"] = self.gpu_name
            data["vram_bytes"] = self.vram_bytes
            data["compute_capability"] = list(self.compute_capability) if self.compute_capability else None
        return data


def _normalize_dtype_override(value: Optional[str]) -> Optional[str]:
    """Normaliza --dtype: auto/None => sin override; float16/bfloat16 => forzado."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "auto"):
        return None
    aliases = {
        "float16": "float16",
        "fp16": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
    }
    if text not in aliases:
        raise ValueError(f"dtype invalido: {value!r}. Usa auto, float16 o bfloat16.")
    return aliases[text]


def resolve_device(device: str = "auto") -> DeviceInfo:
    """Resuelve dispositivo y dtype: auto -> CUDA si esta disponible, si no CPU.

    - CPU: bfloat16.
    - CUDA sm_80+ (Ampere/Ada/Hopper/Blackwell): bfloat16.
    - CUDA anterior (p.ej. T4, sm_75): float16.
    """
    _require_runtime()
    requested = str(device or "auto").strip().lower()
    if requested.startswith("cuda:"):
        requested = "cuda"
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Dispositivo invalido: {device!r}. Usa auto, cpu o cuda.")

    cuda_available = bool(torch.cuda.is_available())
    if requested == "auto":
        use_cuda = cuda_available
    elif requested == "cuda":
        if not cuda_available:
            status = cuda_status()
            meta: list[str] = []
            if status.get("torch_version"):
                meta.append(f"torch {status['torch_version']}")
            meta.append(f"CUDA de torch: {status.get('torch_cuda_version') or 'ninguna'}")
            if status.get("driver_version"):
                meta.append(f"driver NVIDIA: {status['driver_version']}")
            if status.get("driver_cuda_version"):
                meta.append(f"CUDA del driver: {status['driver_cuda_version']}")
            message = "Se solicito --device cuda pero torch no detecta una GPU CUDA utilizable."
            if status.get("reason"):
                message += f" {status['reason']}"
            if meta:
                message += f" ({', '.join(meta)})."
            if status.get("hint"):
                message += f" {status['hint']}"
            raise RuntimeError(message)
        use_cuda = True
    else:
        use_cuda = False

    if not use_cuda:
        return DeviceInfo(device="cpu", dtype_name="bfloat16")

    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    major, minor = torch.cuda.get_device_capability(index)
    dtype_name = "bfloat16" if (int(major), int(minor)) >= (8, 0) else "float16"
    warnings: list[str] = []
    if int(props.total_memory) < MIN_GPU_VRAM_WARN:
        warnings.append(
            f"La GPU '{props.name}' tiene {props.total_memory / (1024 ** 3):.2f} GiB de VRAM; "
            "se recomiendan ~6-8 GiB para cargar Moondream2 completo. Si aparece un error de "
            "memoria (OOM), cierra otras apps que usen la GPU o ejecuta con --device cpu."
        )
    return DeviceInfo(
        device="cuda",
        dtype_name=dtype_name,
        gpu_name=str(props.name),
        vram_bytes=int(props.total_memory),
        compute_capability=(int(major), int(minor)),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Modelo base: descarga local sin duplicar 3.85 GB y carga de bajo consumo
# ---------------------------------------------------------------------------
def _model_dir_ready(model_dir: Path) -> bool:
    for filename in REQUIRED_MODEL_FILES:
        candidate = model_dir / filename
        try:
            if not candidate.is_file() or candidate.stat().st_size == 0:
                return False
        except OSError:
            return False
    return True


def ensure_model_dir(model_dir: Path, log: Callable[[str], None] = print) -> tuple[Path, bool]:
    """Devuelve (carpeta_del_snapshot, se_descargo_ahora)."""
    _require_runtime()
    model_dir = Path(model_dir).expanduser().resolve()
    if _model_dir_ready(model_dir):
        log(f"[Modelo] Snapshot local encontrado: {model_dir}")
        return model_dir, False

    existing_bytes = _dir_size_bytes(model_dir)
    try:
        free_bytes = shutil.disk_usage(_nearest_existing_dir(model_dir)).free
    except OSError:
        free_bytes = None

    needed_bytes = max(0, REQUIRED_DOWNLOAD_BYTES - existing_bytes)
    if free_bytes is not None and free_bytes < needed_bytes:
        raise RuntimeError(
            "No hay espacio suficiente en disco para descargar el modelo base.\n"
            f"  Carpeta destino : {model_dir}\n"
            f"  Espacio libre   : {free_bytes / 1e9:.2f} GB\n"
            f"  Ya descargado   : {existing_bytes / 1e9:.2f} GB\n"
            f"  Falta aprox.    : {needed_bytes / 1e9:.2f} GB (se recomiendan ~5 GB libres)\n"
            "Libera espacio en esa unidad o usa --model-dir en otra unidad/carpeta."
        )

    log(f"[Modelo] Descargando {MODEL_ID} @ {MODEL_REVISION} (~3.85 GB, solo archivos necesarios)...")
    log(f"         Destino: {model_dir}")
    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=str(model_dir),
            allow_patterns=MODEL_ALLOW_PATTERNS,
        )
    except Exception as exc:
        raise RuntimeError(
            f"No se pudo descargar el modelo base desde Hugging Face: {exc}\n"
            "Revisa tu conexion a Internet y vuelve a ejecutar (la descarga se reanuda)."
        ) from exc

    if not _model_dir_ready(model_dir):
        raise RuntimeError(
            f"La descarga no quedo completa en {model_dir}. Faltan archivos requeridos; vuelve a ejecutar."
        )
    return model_dir, True


def _load_remote_package(model_dir: Path) -> tuple[str, Any]:
    """Importa hf_moondream.py del snapshot local como paquete Python aislado.

    Se evita AutoModelForCausalLM.from_pretrained(ruta_local, trust_remote_code=True)
    porque transformers 4.52.4 copia solo las importaciones relativas directas al
    cargar codigo remoto local (omite layers.py, lora.py y rope.py).
    """
    digest = hashlib.sha1(str(model_dir).encode("utf-8")).hexdigest()[:10]
    base_name = f"_moondream2_local_{digest}"
    package_name = base_name
    counter = 0
    while package_name in sys.modules:
        counter += 1
        package_name = f"{base_name}_{counter}"

    pkg_spec = importlib.machinery.ModuleSpec(package_name, loader=None, is_package=True)
    pkg_spec.submodule_search_locations = [str(model_dir)]
    package = importlib.util.module_from_spec(pkg_spec)
    package.__path__ = [str(model_dir)]
    package.__package__ = package_name
    sys.modules[package_name] = package

    module_path = model_dir / "hf_moondream.py"
    module_spec = importlib.util.spec_from_file_location(f"{package_name}.hf_moondream", str(module_path))
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"No se pudo cargar el codigo remoto desde {module_path}")
    hf_module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = hf_module
    module_spec.loader.exec_module(hf_module)
    return package_name, hf_module


def _split_param_name(model: "torch.nn.Module", name: str) -> tuple["torch.nn.Module", str]:
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    return parent, attr


def _load_weights_into_meta_model(
    model: "torch.nn.Module",
    weights_path: Path,
    device: "torch.device",
    dtype: "torch.dtype",
) -> int:
    """Carga model.safetensors tensor por tensor sobre un modelo en meta.

    Cada tensor se envia directo al dispositivo y dtype destino. Asi no se tiene
    a la vez el diccionario completo de pesos y el modelo (pico de ~7.7 GB en RAM).
    """
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    loaded = 0

    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        file_keys = set(handle.keys())
        missing = sorted(set(params) - file_keys)
        unexpected = sorted(file_keys - (set(params) | set(buffers)))
        if missing:
            raise RuntimeError(f"Faltan {len(missing)} pesos en {weights_path}; primeros: {missing[:5]}")
        if unexpected:
            raise RuntimeError(f"Hay {len(unexpected)} pesos inesperados en {weights_path}; primeros: {unexpected[:5]}")

        for name in handle.keys():
            tensor = handle.get_tensor(name)
            if tensor.is_floating_point() and tensor.dtype != dtype:
                tensor = tensor.to(dtype=dtype)
            if tensor.device != device:
                tensor = tensor.to(device=device)

            parent, attr = _split_param_name(model, name)
            if name in params:
                parent._parameters[attr] = torch.nn.Parameter(tensor, requires_grad=False)
            else:
                parent._buffers[attr] = tensor
            loaded += 1

    if loaded != len(file_keys):
        raise RuntimeError(f"Carga incompleta de pesos: {loaded} de {len(file_keys)}")
    return loaded


def _rebuild_nonpersistent_buffers(model: Any, device: "torch.device") -> None:
    """Recrea attn_mask y freqs_cis (buffers persistent=False, no vienen en safetensors)."""
    md = model.model
    cfg = md.config
    max_context = int(cfg.text.max_context)

    attn_mask = torch.tril(torch.ones(1, 1, max_context, max_context, dtype=torch.bool, device=device))
    prefix_len = 1 + (int(cfg.vision.crop_size) // int(cfg.vision.enc_patch_size)) ** 2
    attn_mask[..., :prefix_len, :prefix_len] = True
    md.attn_mask = attn_mask

    md_module = sys.modules[md.__class__.__module__]
    text_module = sys.modules[md_module.text_encoder.__module__]
    freqs_cis = text_module.precompute_freqs_cis(
        cfg.text.dim // (2 * cfg.text.n_heads), max_context
    ).to(device=device, dtype=torch.float32)
    md.text.freqs_cis = freqs_cis

    if hasattr(model, "_is_kv_cache_setup"):
        model._is_kv_cache_setup = False


def _cuda_synchronize(
    device: Any,
    log: Optional[Callable[[str], None]] = None,
    label: str = "",
) -> None:
    """Sincroniza CUDA para que un error asincrono se reporte en la etapa real."""
    if torch is None:
        return
    try:
        target = torch.device(device)
    except Exception:
        return
    if target.type != "cuda":
        return
    try:
        torch.cuda.synchronize(target)
    except Exception as exc:
        where = f" ({label})" if label else ""
        raise RuntimeError(
            f"Fallo CUDA al sincronizar{where}: {type(exc).__name__}: {exc}"
        ) from exc
    if log is not None and label:
        log(f"[CUDA] sync OK: {label}")


def _patch_prepare_crops_for_dtype(
    hf_module: Any,
    dtype: "torch.dtype",
    log: Optional[Callable[[str], None]] = None,
    debug: bool = False,
) -> None:
    """Instala una version segura de prepare_crops para el dispositivo/dtype destino.

    El codigo remoto de 2025-06-21 crea los crops fijando dtype=torch.bfloat16 y
    hace la conversion uint8 -> bfloat16 directamente en CUDA dentro de
    prepare_crops. Para evitar conversiones CPU de PyTorch en esa ruta (donde
    tambien se observo un access violation nativo en Windows/CUDA 13), aqui el
    recorte, el cast a float32 y la normalizacion se hacen integramente en NumPy;
    solo al final se envuelve el array normalizado con torch.from_numpy y se
    transfiere al dispositivo/dtype destino.
    """
    md_module = sys.modules[hf_module.MoondreamModel.__module__]
    original = getattr(md_module, "prepare_crops", None)
    if original is None:
        return
    if getattr(original, "_moondream_crops_wrapper", False):
        return

    overlap_crop_image = getattr(original, "__globals__", {}).get("overlap_crop_image")

    def _dbg(message: str) -> None:
        if debug and log is not None:
            log(f"[Crops] {message}")

    def _prepare_crops_safe(image: Any, config: Any, device: Any) -> tuple["torch.Tensor", Any]:
        target_device = torch.device(device)
        if overlap_crop_image is not None and _np is not None:
            crop_mode = "pyvips" if overlap_crop_image.__globals__.get("HAS_VIPS") else "PIL"
            _dbg(f"inicio (device={target_device}, dtype={dtype}, recorte={crop_mode})")
            np_image = _np.array(image.convert("RGB"))
            _dbg(f"imagen RGB shape={tuple(np_image.shape)} dtype={np_image.dtype}")
            overlap_crops = overlap_crop_image(
                np_image,
                max_crops=config.max_crops,
                overlap_margin=config.overlap_margin,
            )
            raw_crops = overlap_crops["crops"]
            _dbg(
                f"overlap_crop_image ok shape={tuple(getattr(raw_crops, 'shape', ()))} "
                f"tiling={overlap_crops.get('tiling')}"
            )
            # uint8 -> float32 y copia contigua enteramente en NumPy.
            all_crops = _np.ascontiguousarray(
                _np.transpose(raw_crops, (0, 3, 1, 2)),
                dtype=_np.float32,
            )
            _dbg(f"numpy float32 contiguo shape={tuple(all_crops.shape)} bytes={all_crops.nbytes}")
            all_crops *= _np.float32(1.0 / 255.0)
            all_crops -= _np.float32(0.5)
            all_crops /= _np.float32(0.5)
            _dbg("normalizacion numpy ok")
            crops = torch.from_numpy(all_crops)
            _dbg(f"torch.from_numpy ok dtype={crops.dtype} device={crops.device}")
            crops = crops.to(device=target_device, dtype=dtype).contiguous()
            _dbg(f"transferencia ok dtype={crops.dtype} device={crops.device} contiguous={crops.is_contiguous()}")
            _cuda_synchronize(target_device, log=log if debug else None, label="crops transferidos")
            return crops, overlap_crops["tiling"]
        # Respaldo si cambia la implementacion remota: procesa en CPU con el codigo
        # original y luego transfiere el resultado ya contiguo al destino.
        _dbg("sin overlap_crop_image/numpy: usando prepare_crops original en CPU")
        crops, tiling = original(image, config, torch.device("cpu"))
        crops = crops.to(device=target_device, dtype=dtype).contiguous()
        _cuda_synchronize(target_device, log=log if debug else None, label="crops (respaldo)")
        return crops, tiling

    _prepare_crops_safe._moondream_crops_wrapper = True
    _prepare_crops_safe._moondream_crops_orig = original
    _prepare_crops_safe.__name__ = "prepare_crops"
    _prepare_crops_safe.__module__ = original.__module__
    md_module.prepare_crops = _prepare_crops_safe


def _install_stage_probes(
    hf_module: Any,
    log: Callable[[str], None],
) -> None:
    """Envuelve etapas clave del modelo para dejar rastro antes de un crash nativo.

    Solo se instala con --debug-cuda. Sincroniza CUDA tras cada etapa para que un
    error asincrono se atribuya a la etapa correcta en lugar de a una linea CPU
    posterior.
    """
    model_cls = hf_module.MoondreamModel
    for method_name in (
        "encode_image",
        "_run_vision_encoder",
        "_vis_enc",
        "_vis_proj",
        "_prefill",
        "_decode_one_tok",
    ):
        original = getattr(model_cls, method_name, None)
        if original is None or getattr(original, "_moondream_stage_probe", False):
            continue

        def _make_wrapper(method_name: str, original: Any):
            def _wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
                log(f"[Etapa] {method_name} inicio")
                result = original(self, *args, **kwargs)
                _cuda_synchronize(getattr(self, "device", None), log=log, label=f"etapa {method_name} fin")
                log(f"[Etapa] {method_name} fin")
                return result

            _wrapper._moondream_stage_probe = True
            _wrapper.__name__ = getattr(original, "__name__", method_name)
            _wrapper.__doc__ = getattr(original, "__doc__", None)
            return _wrapper

        setattr(model_cls, method_name, _make_wrapper(method_name, original))


def _validate_base_model(model: Any, device_info: DeviceInfo) -> None:
    expected_type = device_info.device
    expected_dtype = device_info.dtype
    meta_names: list[str] = []
    wrong_device: list[tuple[str, str]] = []
    wrong_dtype: list[tuple[str, str]] = []

    for name, param in model.named_parameters():
        if param.is_meta:
            meta_names.append(name)
        elif param.device.type != expected_type:
            wrong_device.append((name, str(param.device)))
        elif param.is_floating_point() and param.dtype != expected_dtype:
            wrong_dtype.append((name, str(param.dtype)))

    for name, buf in model.named_buffers():
        if buf.is_meta:
            meta_names.append("buffer:" + name)
        elif buf.device.type != expected_type:
            wrong_device.append(("buffer:" + name, str(buf.device)))

    md = model.model
    max_context = int(md.config.text.max_context)
    expected_mask = (1, 1, max_context, max_context)
    if tuple(md.attn_mask.shape) != expected_mask or md.attn_mask.dtype != torch.bool:
        raise RuntimeError(
            f"attn_mask invalido: shape={tuple(md.attn_mask.shape)}, dtype={md.attn_mask.dtype}, esperado={expected_mask}"
        )
    if md.text.freqs_cis.dtype != torch.float32:
        raise RuntimeError(f"freqs_cis debe ser float32, es {md.text.freqs_cis.dtype}")

    if meta_names or wrong_dtype or wrong_device:
        raise RuntimeError(
            "Validacion del modelo base fallo: "
            f"meta={meta_names[:5]}, dtype_incorrecto={wrong_dtype[:5]}, device_incorrecto={wrong_device[:5]}"
        )


def load_base_model(
    model_dir: Path,
    device_info: DeviceInfo,
    log: Callable[[str], None] = print,
    debug_cuda: bool = False,
) -> tuple[Any, str]:
    """Construye el modelo en meta y carga los pesos directo a device/dtype destino."""
    _require_runtime()
    dtype = device_info.dtype
    target_device = torch.device(device_info.device)

    log(f"[Modelo] Importando codigo remoto y construyendo arquitectura en meta: {model_dir}")
    t0 = time.perf_counter()
    package_name, hf_module = _load_remote_package(model_dir)

    config = hf_module.HfConfig()
    try:
        raw_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"No se pudo leer {model_dir / 'config.json'}: {exc}") from exc
    # En el repo oficial config.config es {} y se usan los defaults reales 2B.
    if isinstance(raw_config.get("config"), dict):
        config.config = raw_config["config"]

    with torch.device("meta"):
        model = hf_module.HfMoondream(config)

    _patch_prepare_crops_for_dtype(hf_module, dtype, log=log, debug=debug_cuda)

    weights_path = model_dir / "model.safetensors"
    dest_label = "GPU CUDA" if device_info.is_cuda else "CPU"
    log(f"[Modelo] Cargando pesos {device_info.dtype_name} en {dest_label} desde {weights_path.name}...")
    _load_weights_into_meta_model(model, weights_path, target_device, dtype)
    _rebuild_nonpersistent_buffers(model, target_device)
    if device_info.is_cuda:
        _cuda_synchronize(target_device, log=log if debug_cuda else None, label="pesos base cargados")

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    _validate_base_model(model, device_info)
    if debug_cuda:
        _install_stage_probes(hf_module, log)
        log("[Diag] Probes de etapas CUDA instalados (--debug-cuda).")

    total_params = sum(p.numel() for p in model.parameters())
    weight_gib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 3)
    where = f"{device_info.gpu_name} (CUDA)" if device_info.is_cuda else "CPU"
    log(
        f"[Modelo] Listo: {total_params:,} parametros | pesos {device_info.dtype_name} {weight_gib:.2f} GiB | "
        f"{where} | {time.perf_counter() - t0:.1f} s"
    )
    return model, package_name


# ---------------------------------------------------------------------------
# Adaptador PEFT: localizar, extraer del ZIP y validar
# ---------------------------------------------------------------------------
def _is_adapter_dir(path: Path) -> bool:
    return (path / "adapter_config.json").is_file() and (path / "adapter_model.safetensors").is_file()


def _find_adapter_dir(root: Path, max_depth: int = 4) -> Optional[Path]:
    if not root.is_dir():
        return None
    initial = [root, root / "adapter"]
    for candidate in initial:
        if _is_adapter_dir(candidate):
            return candidate

    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        depth = len(current.parts) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d not in ("__MACOSX", "__pycache__")]
        if "adapter_config.json" in filenames and "adapter_model.safetensors" in filenames:
            return current
    return None


def _find_default_adapter() -> Optional[Path]:
    zip_candidates = [
        SCRIPT_DIR / "moondream2_qlora.zip",
        Path.cwd() / "moondream2_qlora.zip",
        Path.home() / "Downloads" / "moondream2_qlora.zip",
        Path.home() / "Descargas" / "moondream2_qlora.zip",
    ]
    for candidate in zip_candidates:
        if candidate.is_file():
            return candidate

    dir_candidates = [
        SCRIPT_DIR / "moondream2_qlora",
        Path.cwd() / "moondream2_qlora",
        Path.home() / "Downloads" / "moondream2_qlora",
        Path.home() / "Descargas" / "moondream2_qlora",
    ]
    for candidate in dir_candidates:
        if _find_adapter_dir(candidate) is not None:
            return candidate
    return None


def _zip_top_level_dir(zf: zipfile.ZipFile) -> Optional[str]:
    names = [
        info.filename.replace("\\", "/")
        for info in zf.infolist()
        if info.filename and not info.filename.startswith("__MACOSX/")
    ]
    if not names:
        return None
    parts = {name.split("/", 1)[0] for name in names}
    if len(parts) != 1:
        return None
    top = next(iter(parts))
    # Si hay archivos sueltos en la raiz del ZIP, no se considera carpeta unica.
    if any("/" not in name for name in names):
        return None
    return top


def _safe_extract_zip(zip_path: Path, destination: Path) -> None:
    root = destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP corrupto en {zip_path}: {bad_member}")
        for info in zf.infolist():
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.endswith("/"):
                continue
            rel = Path(raw_name)
            if (
                rel.is_absolute()
                or rel.drive
                or any(part in ("", "..") for part in rel.parts)
                or any(":" in part for part in rel.parts)
            ):
                raise RuntimeError(f"Entrada ZIP no segura: {info.filename!r}")
            target = (root / rel).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Entrada ZIP fuera del destino permitido: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def prepare_adapter(
    adapter_arg: Optional[str],
    extract_dir: Optional[Path] = None,
    log: Callable[[str], None] = print,
) -> tuple[Path, Path]:
    """Devuelve (carpeta_del_adaptador, origen_indicado)."""
    if adapter_arg is None:
        found = _find_default_adapter()
        if found is None:
            raise FileNotFoundError(
                "No se indico --adapter y no se encontro moondream2_qlora.zip junto a los scripts, "
                "en el directorio actual ni en Descargas. Pasa la ruta con --adapter RUTA o "
                "coloca moondream2_qlora.zip en la carpeta modelo_complementario."
            )
        source = found
    else:
        source = Path(adapter_arg).expanduser().resolve()

    if not source.exists():
        raise FileNotFoundError(f"No existe el adaptador indicado: {source}")

    if source.is_dir():
        adapter_dir = _find_adapter_dir(source)
        if adapter_dir is None:
            raise RuntimeError(
                f"No se encontro adapter_config.json + adapter_model.safetensors dentro de {source}"
            )
        return adapter_dir, source

    if source.suffix.lower() != ".zip":
        raise ValueError(f"--adapter debe ser un .zip o una carpeta, se recibio: {source}")

    if extract_dir is not None:
        destination = Path(extract_dir).expanduser().resolve()
        adapter_dir = _find_adapter_dir(destination) if destination.is_dir() else None
        if adapter_dir is None:
            log(f"[Adaptador] Extrayendo {source.name} en {destination}...")
            _safe_extract_zip(source, destination)
            adapter_dir = _find_adapter_dir(destination)
        if adapter_dir is None:
            raise RuntimeError(f"Se extrajo el ZIP en {destination}, pero no se encontro el adaptador PEFT.")
        return adapter_dir, source

    # Extraccion por defecto estilo Explorador de Windows: si el ZIP tiene una
    # sola carpeta raiz (moondream2_qlora/), se extrae junto al ZIP.
    natural = source.with_suffix("")
    adapter_dir = _find_adapter_dir(natural) if natural.is_dir() else None
    if adapter_dir is not None:
        return adapter_dir, source

    with zipfile.ZipFile(source, "r") as zf:
        top = _zip_top_level_dir(zf)
    destination = source.parent if top else natural
    log(f"[Adaptador] Extrayendo {source.name} en {destination}...")
    _safe_extract_zip(source, destination)

    search_root = destination / top if top else destination
    adapter_dir = _find_adapter_dir(search_root)
    if adapter_dir is None and search_root != destination:
        adapter_dir = _find_adapter_dir(destination)
    if adapter_dir is None:
        raise RuntimeError(f"No se encontro adapter_config.json + adapter_model.safetensors dentro de {source}")
    return adapter_dir, source


def read_adapter_config(adapter_dir: Path, log: Callable[[str], None] = print) -> dict[str, Any]:
    config_path = Path(adapter_dir) / "adapter_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"No se pudo leer {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"adapter_config.json invalido en {adapter_dir}")

    peft_type = str(config.get("peft_type", "")).upper()
    if peft_type != "LORA":
        raise RuntimeError(f"El adaptador debe ser LoRA (peft_type=LORA), se encontro peft_type={peft_type!r}")
    task_type = str(config.get("task_type", "")).upper()
    if task_type != "FEATURE_EXTRACTION":
        raise RuntimeError(
            "El adaptador debe tener task_type=FEATURE_EXTRACTION (compatible con HfMoondream), "
            f"se encontro {task_type!r}"
        )
    adapter_base = config.get("base_model_name_or_path")
    if adapter_base and adapter_base != MODEL_ID:
        log(
            f"[AVISO] El adaptador declara base_model_name_or_path={adapter_base!r}; "
            f"se intentara cargar igualmente sobre {MODEL_ID!r} @ {MODEL_REVISION}."
        )
    return config


def load_adapter(
    base_model: Any,
    adapter_dir: Path,
    torch_device: "torch.device",
    log: Callable[[str], None] = print,
) -> tuple[Any, int, int]:
    """Carga el LoRA PEFT sobre el modelo base ya cargado. Devuelve (peft_model, modulos, params)."""
    _require_runtime()
    log(f"[Adaptador] Cargando LoRA PEFT desde {adapter_dir}...")
    t0 = time.perf_counter()
    try:
        peft_model = PeftModel.from_pretrained(
            base_model,
            str(adapter_dir),
            is_trainable=False,
            torch_device=str(torch_device),
        )
    except Exception as exc:
        raise RuntimeError(f"No se pudo cargar el adaptador PEFT sobre el modelo base: {exc}") from exc
    peft_model.eval()
    base_model.eval()

    if peft_model.get_base_model() is not base_model:
        raise RuntimeError("PeftModel no envuelve exactamente al modelo base cargado.")

    # PEFT crea los modulos LoRA en el dispositivo del base, pero nos aseguramos
    # (p. ej. si se cargo con torch_device distinto por alguna version de PEFT).
    target_type = torch.device(torch_device).type
    for _name, param in base_model.named_parameters():
        if ".lora_" in _name and param.device.type != target_type:
            param.data = param.data.to(device=torch_device)

    blocks = len(base_model.model.text.blocks)
    expected_modules = blocks * 4  # qkv, proj, fc1, fc2 por bloque de texto
    lora_a = [n for n, _ in base_model.named_parameters() if ".lora_A." in n]
    lora_b = [n for n, _ in base_model.named_parameters() if ".lora_B." in n]
    if len(lora_a) != expected_modules or len(lora_b) != expected_modules:
        raise RuntimeError(
            f"LoRA inesperado: se esperaban {expected_modules} modulos A y B, "
            f"se encontraron {len(lora_a)} A y {len(lora_b)} B."
        )

    lora_count = sum(
        p.numel() for n, p in base_model.named_parameters() if ".lora_A." in n or ".lora_B." in n
    )
    log(
        f"[Adaptador] Listo: {len(lora_a)} modulos LoRA ({lora_count:,} parametros) | "
        f"{time.perf_counter() - t0:.2f} s"
    )
    return peft_model, len(lora_a), lora_count


# ---------------------------------------------------------------------------
# Inferencia y liberacion de caches
# ---------------------------------------------------------------------------
def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        try:
            torch.cuda.manual_seed_all(seed)
        except Exception:
            pass


def _release_kv_caches(base_model: Any) -> int:
    md = base_model.model
    removed = 0
    for block in md.text.blocks:
        if "kv_cache" in block._modules:
            del block._modules["kv_cache"]
            removed += 1
    if hasattr(base_model, "_is_kv_cache_setup"):
        base_model._is_kv_cache_setup = False
    gc.collect()
    return removed


def is_oom_error(exc: BaseException) -> bool:
    """Detecta errores de memoria (CUDA OOM, CPU OOM, MemoryError)."""
    if isinstance(exc, MemoryError):
        return True
    if torch is not None:
        oom_classes: list[type] = []
        for candidate in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        ):
            if isinstance(candidate, type) and candidate not in oom_classes:
                oom_classes.append(candidate)
        if oom_classes and isinstance(exc, tuple(oom_classes)):
            return True
    text = str(exc).lower()
    return "out of memory" in text or "cannot allocate memory" in text


def oom_message(device_info: Optional[DeviceInfo] = None) -> str:
    if device_info is not None and device_info.is_cuda:
        return (
            "Memoria de GPU insuficiente (CUDA OOM) para ejecutar la inferencia. "
            "Cierra otros programas que usen la GPU (navegador, juegos, otros modelos), "
            "reduce --max-tokens o ejecuta con --device cpu. "
            f"VRAM detectada: {(device_info.vram_bytes or 0) / (1024 ** 3):.2f} GiB. "
            "Se recomiendan ~6-8 GiB para Moondream2 completo."
        )
    return (
        "Memoria RAM insuficiente para ejecutar la inferencia. Cierra aplicaciones pesadas "
        "(navegador, etc.) para liberar memoria, usa una maquina con mas RAM o una GPU NVIDIA "
        "con ~6-8 GiB de VRAM."
    )


def _validate_positive_int(value: Any, name: str) -> int:
    try:
        ivalue = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} debe ser un entero positivo") from exc
    if ivalue <= 0:
        raise ValueError(f"{name} debe ser mayor que 0")
    return ivalue


def _validate_temperature(value: Any) -> float:
    try:
        fvalue = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("temperature debe ser un numero >= 0") from exc
    if fvalue < 0:
        raise ValueError("temperature debe ser >= 0")
    return fvalue


def _validate_top_p(value: Any) -> float:
    try:
        fvalue = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_p debe ser un numero en (0, 1]") from exc
    if not (0.0 < fvalue <= 1.0):
        raise ValueError("top_p debe estar en el rango (0, 1]")
    return fvalue


# ---------------------------------------------------------------------------
# Imagenes
# ---------------------------------------------------------------------------
def open_image_file(image_path: str | Path) -> "Image.Image":
    """Abre una imagen local y la convierte a RGB (aplicando orientacion EXIF)."""
    _require_runtime()
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No existe la imagen indicada: {path}")
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise ValueError(f"No se pudo abrir la imagen {path}: {exc}") from exc
    return image


def decode_image_bytes(data: bytes, max_bytes: Optional[int] = None, source: str = "la peticion") -> "Image.Image":
    """Decodifica bytes de imagen (JPEG/PNG/WEBP/BMP/GIF...) a RGB."""
    _require_runtime()
    if max_bytes is not None and len(data) > max_bytes:
        raise ValueError(
            f"La imagen pesa {len(data) / (1024 * 1024):.1f} MB y supera el limite de "
            f"{max_bytes / (1024 * 1024):.1f} MB."
        )
    if not data:
        raise ValueError("No se recibieron datos de imagen.")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise ValueError(f"No se pudo decodificar la imagen recibida ({source}): {exc}") from exc
    return image


# ---------------------------------------------------------------------------
# Motor: carga unica y multiples inferencias
# ---------------------------------------------------------------------------
class MoondreamEngine:
    """Carga Moondream2 (+ adaptador LoRA opcional) una sola vez y ejecuta inferencias.

    Uso tipico:
        engine = MoondreamEngine(device="auto").load()
        try:
            resultado = engine.infer(imagen_pil, "Describe la imagen.")
        finally:
            engine.close()

    `infer()` es seguro de llamar desde varios hilos: las inferencias se serializan
    con un lock interno porque el modelo comparte los KV cache entre llamadas.
    """

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        adapter: Optional[str | Path] = None,
        extract_dir: Optional[str | Path] = None,
        device: str = "auto",
        use_adapter: bool = True,
        log: Optional[Callable[[str], None]] = print,
        dtype: Optional[str] = None,
        debug_cuda: bool = False,
    ) -> None:
        self.model_dir_arg: Path = Path(model_dir).expanduser() if model_dir else default_model_dir()
        self.adapter_arg: Optional[str] = str(adapter) if adapter is not None else None
        self.extract_dir: Optional[Path] = Path(extract_dir).expanduser() if extract_dir else None
        self.requested_device = device or "auto"
        self.use_adapter = bool(use_adapter)
        self.dtype_arg = _normalize_dtype_override(dtype)
        self.debug_cuda = bool(debug_cuda)
        self._log: Callable[[str], None] = log if log is not None else (lambda *_a, **_k: None)

        self.device_info: Optional[DeviceInfo] = None
        self.base_model: Any = None
        self.peft_model: Any = None
        self.package_name: Optional[str] = None
        self.model_dir: Optional[Path] = None
        self.adapter_dir: Optional[Path] = None
        self.adapter_source: Optional[Path] = None
        self.adapter_config: Optional[dict[str, Any]] = None
        self.adapter_modules: int = 0
        self.adapter_params: int = 0
        self.merged_info: Optional[dict[str, Any]] = None

        self._loaded = False
        self._closed = False
        self._loaded_at: Optional[float] = None
        self._inference_lock = threading.Lock()

    # -- estado ------------------------------------------------------------
    @property
    def loaded(self) -> bool:
        return self._loaded and self.base_model is not None

    def model_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "model_dir": str(self.model_dir or self.model_dir_arg),
            "device": self.device_info.device if self.device_info else None,
            "dtype": self.device_info.dtype_name if self.device_info else None,
            "merged": bool(self.merged_info),
        }
        if self.merged_info is not None:
            info["merged_info"] = dict(self.merged_info)
        if self.device_info is not None and self.device_info.is_cuda:
            info["gpu_name"] = self.device_info.gpu_name
            info["vram_bytes"] = self.device_info.vram_bytes
            info["compute_capability"] = (
                list(self.device_info.compute_capability) if self.device_info.compute_capability else None
            )
        return info

    def adapter_info(self) -> Optional[dict[str, Any]]:
        if self.adapter_config is None or self.adapter_dir is None:
            return None
        cfg = self.adapter_config
        return {
            "source": str(self.adapter_source) if self.adapter_source else None,
            "adapter_dir": str(self.adapter_dir),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "lora_dropout": cfg.get("lora_dropout"),
            "task_type": cfg.get("task_type"),
            "target_modules": cfg.get("target_modules"),
            "modules": self.adapter_modules,
            "parameters": self.adapter_params,
        }

    def health(self) -> dict[str, Any]:
        cuda_info = cuda_status()
        cuda_available = bool(cuda_info.get("available"))
        data: dict[str, Any] = {
            "status": "ok" if self.loaded else "loading",
            "loaded": self.loaded,
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "model_dir": str(self.model_dir or self.model_dir_arg),
            "requested_device": self.requested_device,
            "cuda_available": cuda_available,
            "torch_version": cuda_info.get("torch_version") or pkg_version("torch"),
            "torch_cuda_version": cuda_info.get("torch_cuda_version"),
            "cuda": cuda_info,
            "device": self.device_info.device if self.device_info else None,
            "dtype": self.device_info.dtype_name if self.device_info else None,
            "gpu": None,
            "adapter_loaded": self.peft_model is not None,
            "adapter": self.adapter_info(),
            "merged": bool(self.merged_info),
            "merged_info": dict(self.merged_info) if self.merged_info is not None else None,
            "loaded_at": self._loaded_at,
            "uptime_seconds": round(time.time() - self._loaded_at, 1) if self._loaded_at else None,
            "versions": versions_dict(),
        }
        if self.device_info is not None and self.device_info.is_cuda:
            data["gpu"] = {
                "name": self.device_info.gpu_name,
                "vram_bytes": self.device_info.vram_bytes,
                "compute_capability": (
                    list(self.device_info.compute_capability) if self.device_info.compute_capability else None
                ),
            }
        return data

    # -- ciclo de vida -----------------------------------------------------
    def load(self) -> "MoondreamEngine":
        if self.loaded:
            return self
        if self._closed:
            raise RuntimeError("El motor ya fue cerrado; crea una instancia nueva.")
        check_dependencies()
        t0 = time.perf_counter()

        device_info = resolve_device(self.requested_device)
        if self.dtype_arg is not None:
            if device_info.is_cuda:
                capability = device_info.compute_capability or (0, 0)
                if self.dtype_arg == "bfloat16" and capability < (8, 0):
                    raise RuntimeError(
                        f"La GPU {device_info.gpu_name} (sm_{capability[0]}{capability[1]}) no soporta bfloat16; "
                        "usa --dtype float16."
                    )
                if self.dtype_arg != device_info.dtype_name:
                    self._log(
                        f"[Dispositivo] dtype forzado por --dtype: {self.dtype_arg} "
                        f"(auto habria usado {device_info.dtype_name})"
                    )
                    device_info = replace(device_info, dtype_name=self.dtype_arg)
            elif self.dtype_arg != device_info.dtype_name:
                self._log(
                    f"[AVISO] En CPU se usa {device_info.dtype_name}; se ignora dtype solicitado {self.dtype_arg}."
                )
        self.device_info = device_info
        for warning in device_info.warnings:
            self._log(f"[AVISO] {warning}")
        torch_cuda = torch_cuda_build_version()
        self._log(
            f"[Diagnostico] python={sys.version.split()[0]} torch={pkg_version('torch')} "
            f"cuda_torch={torch_cuda or 'ninguna'} numpy={pkg_version('numpy')} "
            f"device={device_info.device} dtype={device_info.dtype_name} debug_cuda={self.debug_cuda}"
        )
        if device_info.is_cuda:
            self._log(
                f"[Dispositivo] CUDA: {device_info.gpu_name} | "
                f"VRAM {(device_info.vram_bytes or 0) / (1024 ** 3):.2f} GiB | "
                f"dtype {device_info.dtype_name} | sm_{device_info.compute_capability[0]}{device_info.compute_capability[1]} | "
                f"torch {_torch_version_label() or '?'} (CUDA {torch_cuda or '?'})"
            )
        else:
            self._log("[Dispositivo] CPU | dtype bfloat16 (sin GPU CUDA disponible)")
            status = cuda_status()
            if status.get("detected") and not status.get("available"):
                if status.get("reason"):
                    self._log(f"[AVISO] CUDA no utilizable: {status['reason']}")
                if status.get("hint"):
                    self._log(f"[AVISO] {status['hint']}")
            elif str(self.requested_device).strip().lower() == "cpu" and torch_cuda:
                self._log(
                    f"[Dispositivo] CPU solicitado explicitamente con torch compilado con CUDA {torch_cuda} "
                    f"(driver: {status.get('driver_version') or 'no detectado'}, "
                    f"CUDA del driver: {status.get('driver_cuda_version') or 'no detectada'})."
                )
            mem_free, mem_total = available_memory_bytes()
            if mem_free is not None and mem_total is not None and mem_free < MIN_AVAILABLE_RAM_WARN:
                self._log(
                    f"[AVISO] RAM libre: {mem_free / 1e9:.2f} GB de {mem_total / 1e9:.2f} GB. "
                    f"Se recomiendan ~{MIN_AVAILABLE_RAM_WARN / 1e9:.1f} GB libres para cargar "
                    "los pesos + caches. Cierra apps pesadas para evitar MemoryError."
                )

        # Un modelo fusionado ya incluye el LoRA en los pesos densos: no se le debe
        # aplicar otro adaptador PEFT encima (se omitiria el adaptador por defecto
        # aunque no se pase --no-adapter).
        merged_info = read_merged_model_info(self.model_dir_arg)
        if merged_info is not None:
            if self.use_adapter:
                if self.adapter_arg is not None:
                    raise RuntimeError(
                        f"El modelo en {self.model_dir_arg} ya contiene el LoRA fusionado "
                        f"({MERGED_MARKER_NAME}); no se puede cargar otro adaptador encima. "
                        "Usa --no-adapter o indica un modelo base."
                    )
                self.use_adapter = False
                self._log(
                    f"[Modelo] Modelo fusionado detectado ({MERGED_MARKER_NAME}); "
                    "se omite el adaptador PEFT y se usan los pesos densos directamente."
                )
        self.merged_info = merged_info

        # El adaptador se prepara antes de cargar el modelo: si falta, falla rapido.
        adapter_dir: Optional[Path] = None
        adapter_source: Optional[Path] = None
        adapter_config: Optional[dict[str, Any]] = None
        if self.use_adapter:
            adapter_dir, adapter_source = prepare_adapter(self.adapter_arg, self.extract_dir, log=self._log)
            adapter_config = read_adapter_config(adapter_dir, log=self._log)

        model_dir, _downloaded = ensure_model_dir(self.model_dir_arg, log=self._log)
        self.model_dir = model_dir
        base_model, package_name = load_base_model(
            model_dir,
            device_info,
            log=self._log,
            debug_cuda=self.debug_cuda,
        )
        self.base_model = base_model
        self.package_name = package_name

        try:
            if self.use_adapter and adapter_dir is not None:
                if self.debug_cuda:
                    self._log("[Diag] cargando adaptador PEFT...")
                peft_model, modules, params = load_adapter(
                    base_model, adapter_dir, torch.device(device_info.device), log=self._log
                )
                self.peft_model = peft_model
                self.adapter_dir = adapter_dir
                self.adapter_source = adapter_source
                self.adapter_config = adapter_config
                self.adapter_modules = modules
                self.adapter_params = params
                if device_info.is_cuda:
                    _cuda_synchronize(
                        torch.device(device_info.device),
                        log=self._log if self.debug_cuda else None,
                        label="adaptador PEFT cargado",
                    )
        except Exception:
            self._cleanup_resources()
            self._closed = False
            raise

        self._loaded = True
        self._loaded_at = time.time()
        self._log(f"[Motor] Listo en {time.perf_counter() - t0:.1f} s (el modelo queda cargado para varias inferencias)")
        return self

    def _cleanup_resources(self) -> None:
        base = self.base_model
        peft = self.peft_model
        if base is not None:
            try:
                _release_kv_caches(base)
            except Exception:
                pass
        self.peft_model = None
        self.base_model = None
        if peft is not None:
            del peft
        if base is not None:
            del base
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        package_name = self.package_name
        if package_name:
            for module_name in list(sys.modules):
                if module_name == package_name or module_name.startswith(package_name + "."):
                    sys.modules.pop(module_name, None)
        self.package_name = None
        self.merged_info = None
        self._loaded = False

    def close(self) -> None:
        """Libera el modelo, caches y modulos remotos. Idempotente."""
        if self._closed:
            return
        self._cleanup_resources()
        self._closed = True
        self._log("[Motor] Modelo liberado.")

    def __enter__(self) -> "MoondreamEngine":
        return self.load()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- inferencia --------------------------------------------------------
    def _max_available_tokens(self, prompt_text: str) -> Optional[int]:
        """Tokens maximos que se pueden generar sin salir del contexto del modelo."""
        try:
            base = self.base_model
            cfg = base.model.config
            max_context = int(cfg.text.max_context)
            templates = cfg.tokenizer.templates.get("query") or {}
            prefix = templates.get("prefix") or []
            suffix = templates.get("suffix") or []
            question_tokens = len(base.model.tokenizer.encode(prompt_text).ids)
            # encode_image prefill: bos + imagen (1 + grid^2 tokens), ver attn_mask del modelo.
            image_tokens = 1 + (int(cfg.vision.crop_size) // int(cfg.vision.enc_patch_size)) ** 2
            prompt_tokens = len(prefix) + question_tokens + len(suffix)
            return max_context - image_tokens - prompt_tokens
        except Exception:
            return None

    def _run_query(
        self,
        image: Any,
        prompt: str,
        settings: dict[str, Any],
        seed: int,
        *,
        stream: bool,
        on_chunk: Optional[Callable[[str, str], None]],
        pass_name: str,
        disable_adapter: bool,
    ) -> tuple[str, float]:
        base = self.base_model
        use_disabled = disable_adapter and self.peft_model is not None
        adapter_ctx = self.peft_model.disable_adapter() if use_disabled else contextlib.nullcontext()
        chunks: list[str] = []
        _seed_all(seed)
        started = time.perf_counter()
        if self.debug_cuda:
            self._log(
                f"[Diag] query inicio pass={pass_name} stream={stream} "
                f"device={getattr(self.device_info, 'device', '?')} dtype={getattr(self.device_info, 'dtype_name', '?')}"
            )
        try:
            with torch.inference_mode(), adapter_ctx:
                # Se llama a base_model.query (no a peft_model.query): PEFT modifica
                # las capas del modelo base in-place y HfMoondream expone query ahi.
                output = base.query(image, prompt, stream=stream, settings=settings)
                if self.debug_cuda:
                    self._log(f"[Diag] base.query retorno pass={pass_name}")
                answer_iter = output.get("answer", "") if isinstance(output, dict) else output
                if stream and not isinstance(answer_iter, str) and hasattr(answer_iter, "__iter__"):
                    if self.debug_cuda:
                        self._log(f"[Diag] stream inicio pass={pass_name}")
                    for chunk in answer_iter:
                        text = str(chunk)
                        if text:
                            chunks.append(text)
                            if on_chunk is not None:
                                on_chunk(pass_name, text)
                    if self.debug_cuda:
                        self._log(f"[Diag] stream fin pass={pass_name} chars={len(''.join(chunks))}")
                else:
                    text = str(answer_iter)
                    if text:
                        chunks.append(text)
                        if on_chunk is not None:
                            on_chunk(pass_name, text)
                if self.debug_cuda:
                    _cuda_synchronize(
                        torch.device(self.device_info.device),
                        log=self._log,
                        label=f"query fin pass={pass_name}",
                    )
            elapsed = time.perf_counter() - started
        finally:
            # Los KV cache se crean al vuelo y ocupan ~0.4 GB; se liberan tras cada pasada.
            try:
                _release_kv_caches(base)
            except Exception:
                pass
            if self.device_info is not None and self.device_info.is_cuda and torch is not None:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return "".join(chunks).strip(), elapsed

    @staticmethod
    def _notify(callback: Optional[Callable[[dict[str, Any]], None]], event: dict[str, Any]) -> None:
        if callback is not None:
            callback(event)

    def infer(
        self,
        image: Any,
        prompt: str,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        seed: int = DEFAULT_SEED,
        compare_base: bool = False,
        stream: bool = False,
        on_chunk: Optional[Callable[[str, str], None]] = None,
        on_step: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        """Ejecuta una inferencia (o dos si compare_base=True) con el modelo ya cargado.

        Args:
            image: PIL.Image RGB.
            prompt: pregunta/instruccion (no vacia).
            max_tokens, temperature, top_p, seed: parametros de generacion.
            compare_base: si hay adaptador, ejecuta tambien la pasada BASE sin LoRA
                usando disable_adapter() sin recargar el modelo.
            stream: si True, pide al modelo streaming y llama on_chunk(pass_name, texto).
            on_chunk: callback(pass_name, texto) por cada fragmento generado.
            on_step: callback(evento) con eventos:
                {"event": "base_start"|"base_result"|"adapter_start"|"adapter_result",
                 "pass": "base"|"adapter", "index": i, "total_passes": n,
                 "answer": str (solo en *_result), "seconds": float (solo en *_result)}.

        Returns:
            {
              "answer": respuesta principal (adaptador si existe; si no, base),
              "base": {"answer": str|None, "seconds": float|None, "skipped": bool},
              "adapter": {"answer": str, "seconds": float, "skipped": False} | None,
              "compare_base": bool,
              "adapter_loaded": bool,
              "generation": {"max_tokens", "temperature", "top_p", "seed", "stream"},
              "total_seconds": float,
            }
        """
        if not self.loaded:
            raise RuntimeError("El modelo no esta cargado. Llama a engine.load() antes de inferir.")

        prompt_text = str(prompt or "").strip()
        if not prompt_text:
            raise ValueError("El prompt no puede estar vacio.")
        max_tokens = _validate_positive_int(max_tokens, "max_tokens")
        temperature = _validate_temperature(temperature)
        top_p = _validate_top_p(top_p)
        seed = int(seed)

        has_adapter = self.peft_model is not None
        compare_base = bool(compare_base) and has_adapter
        passes = (["base"] if compare_base else []) + (["adapter"] if has_adapter else ["base"])

        with self._inference_lock:
            if not self.loaded:
                raise RuntimeError("El modelo no esta cargado.")
            if self.debug_cuda:
                self._log(
                    f"[Diag] infer inicio passes={passes} max_tokens={max_tokens} "
                    f"imagen={getattr(image, 'width', '?')}x{getattr(image, 'height', '?')}"
                )
            available = self._max_available_tokens(prompt_text)
            if available is not None and max_tokens > available:
                raise ValueError(
                    f"max_tokens={max_tokens} excede el maximo disponible ({max(available, 0)}) para este prompt. "
                    "Reduce max_tokens o acorta el prompt."
                )
            if available is not None and available <= 0:
                raise ValueError("El prompt es demasiado largo para el contexto del modelo. Acortalo.")

            settings = {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "variant": None,  # obligatorio en moondream 2025-06-21 (si falta: KeyError: 'variant')
            }
            results: dict[str, Any] = {
                "base": {"answer": None, "seconds": None, "skipped": True},
                "adapter": None,
            }
            started_all = time.perf_counter()

            for pass_name in passes:
                index = passes.index(pass_name) + 1
                event_base = {
                    "pass": pass_name,
                    "index": index,
                    "total_passes": len(passes),
                }
                self._notify(on_step, {"event": f"{pass_name}_start", **event_base})
                answer, seconds = self._run_query(
                    image,
                    prompt_text,
                    settings,
                    seed,
                    stream=stream,
                    on_chunk=on_chunk,
                    pass_name=pass_name,
                    disable_adapter=(pass_name == "base"),
                )
                seconds_rounded = round(seconds, 3)
                results[pass_name] = {"answer": answer, "seconds": seconds_rounded, "skipped": False}
                self._notify(
                    on_step,
                    {
                        "event": f"{pass_name}_result",
                        **event_base,
                        "answer": answer,
                        "seconds": seconds_rounded,
                    },
                )

            total_seconds = round(time.perf_counter() - started_all, 3)
            primary = results["adapter"]["answer"] if has_adapter else results["base"]["answer"]
            return {
                "answer": primary,
                "base": results["base"],
                "adapter": results["adapter"],
                "compare_base": compare_base,
                "adapter_loaded": has_adapter,
                "generation": {
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "seed": seed,
                    "stream": bool(stream),
                },
                "total_seconds": total_seconds,
            }
