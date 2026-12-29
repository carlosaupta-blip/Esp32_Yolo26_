#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Instalador automatico de dependencias de Moondream2 (CPU o GPU NVIDIA CUDA).

Que hace al ejecutarlo:
1. Detecta si hay GPU NVIDIA y que version de CUDA soporta el driver
   (`nvidia-smi`, compartido con el motor via `cuda_probe.py`).
2. Si ya hay un `torch` CUDA que funciona en este equipo (se comprueba en un
   subproceso con `torch.cuda.is_available()`), se CONSERVA sin reinstalarlo,
   sin importar su version exacta.
3. Si hay GPU NVIDIA y el torch instalado no usa CUDA, instala
   `torch==2.11.0+<cu130|cu128|cu126>` segun el driver. Cualquier driver CUDA
   13.x (incluido 13.3) usa `cu130` por compatibilidad de version menor.
4. Sin GPU NVIDIA: instala `torch==2.11.0` (CPU) SOLO si no hay torch instalado.
5. Instala las demas dependencias de requirements.txt (transformers, peft,
   fastapi, uvicorn, python-multipart, etc.).
6. Verifica que torch y las librerias cargan correctamente e informa si CUDA
   quedo disponible, con el build CUDA de torch y la GPU detectada.

Uso:
    python instalar_dependencias.py            # instala segun lo detectado
    python instalar_dependencias.py --dry-run  # solo muestra el plan y comandos
    python instalar_dependencias.py --cpu      # fuerza instalacion/uso CPU
    python instalar_dependencias.py --cuda     # exige GPU NVIDIA (error si no hay)
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cuda_probe

REQUIREMENTS_PATH = SCRIPT_DIR / "requirements.txt"

TORCH_VERSION = "2.14.0"
PYTORCH_INDEX_URL = "https://download.pytorch.org/whl/{tag}"
PYPI_SIMPLE_URL = "https://pypi.org/simple"


# ---------------------------------------------------------------------------
# Deteccion de GPU NVIDIA / CUDA
# ---------------------------------------------------------------------------
@dataclass
class GpuInfo:
    names: list[str]
    total_memory_mb: Optional[int] = None
    driver_version: Optional[str] = None
    cuda_version: Optional[tuple[int, int]] = None
    cuda_version_raw: Optional[str] = None
    source: str = "nvidia-smi"

    @property
    def display_name(self) -> str:
        unique = list(dict.fromkeys(n for n in self.names if n))
        return ", ".join(unique) if unique else "GPU NVIDIA"


def find_nvidia_smi() -> Optional[str]:
    return cuda_probe.find_nvidia_smi()


def detect_gpu() -> Optional[GpuInfo]:
    """Devuelve GpuInfo si nvidia-smi reporta una GPU NVIDIA; si no, None."""
    info = cuda_probe.detect_nvidia_smi(force=True)
    if not info.gpu_detected:
        return None
    return GpuInfo(
        names=list(info.gpus) or ["GPU NVIDIA"],
        total_memory_mb=info.total_memory_mb,
        driver_version=info.driver_version,
        cuda_version=info.cuda_version,
        cuda_version_raw=info.cuda_version_raw,
        source=info.exe or "nvidia-smi",
    )


def choose_cuda_tag(cuda_version: Optional[tuple[int, int]]) -> Optional[str]:
    """Elige el indice CUDA de PyTorch segun la version de CUDA del driver.

    Ver `cuda_probe.choose_cuda_tag`: CUDA 13.x -> cu130, 12.8+ -> cu128,
    12.1+ -> cu126, anterior -> None.
    """
    return cuda_probe.choose_cuda_tag(cuda_version)


def installed_torch_version() -> Optional[str]:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


RUNTIME_PROBE_CODE = r"""
import json
res = {
    "ok": False,
    "torch": None,
    "torch_cuda_build": None,
    "cuda_available": False,
    "device_count": 0,
    "error": None,
}
try:
    import torch
    res["torch"] = str(torch.__version__)
    build = getattr(getattr(torch, "version", None), "cuda", None)
    res["torch_cuda_build"] = str(build) if build else None
    available = bool(torch.cuda.is_available())
    res["cuda_available"] = available
    if available:
        res["device_count"] = int(torch.cuda.device_count())
    res["ok"] = True
except Exception as exc:
    res["error"] = "%s: %s" % (type(exc).__name__, exc)
print("RUNTIME_PROBE_JSON=" + json.dumps(res, ensure_ascii=False))
"""


def probe_torch_cuda_runtime(timeout: float = 90.0) -> dict[str, Any]:
    """Comprueba en un subproceso si el torch instalado usa CUDA de verdad.

    Importar torch en el propio proceso del instalador inicializaria CUDA y
    dejaria el estado cargado antes de decidir; el subproceso lo aísla y
    devuelve el resultado aunque torch falle al importar.
    """
    result: dict[str, Any] = {
        "ok": False,
        "torch": None,
        "torch_cuda_build": None,
        "cuda_available": False,
        "device_count": 0,
        "error": None,
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", RUNTIME_PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("RUNTIME_PROBE_JSON="):
            try:
                data = json.loads(line.split("=", 1)[1])
                if isinstance(data, dict):
                    result.update(data)
                return result
            except Exception as exc:
                result["error"] = f"JSON invalido: {exc}"
                return result
    detail = (proc.stderr or proc.stdout or "").strip().splitlines()
    result["error"] = detail[-1][:300] if detail else f"codigo de salida {proc.returncode}"
    return result


# ---------------------------------------------------------------------------
# Plan de instalacion
# ---------------------------------------------------------------------------
@dataclass
class InstallPlan:
    gpu: Optional[GpuInfo]
    installed_torch: Optional[str]
    torch_action: str  # "keep" | "install_cuda" | "install_cpu" | "error"
    cuda_tag: Optional[str] = None
    torch_command: Optional[list[str]] = None
    requirements_command: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    torch_runtime: Optional[dict[str, Any]] = None


def _pip_base(python_exe: str) -> list[str]:
    return [python_exe, "-m", "pip", "install"]


def build_plan(
    gpu: Optional[GpuInfo],
    installed_torch: Optional[str],
    *,
    python_exe: str = sys.executable,
    requirements_path: Path = REQUIREMENTS_PATH,
    force_cpu: bool = False,
    force_cuda: bool = False,
    cuda_runtime: Optional[dict[str, Any]] = None,
) -> InstallPlan:
    pip = _pip_base(python_exe)
    requirements_command = pip + ["-r", str(requirements_path)]
    notes: list[str] = []
    warnings: list[str] = []

    if force_cuda and gpu is None:
        return InstallPlan(
            gpu=gpu,
            installed_torch=installed_torch,
            torch_action="error",
            requirements_command=requirements_command,
            notes=["Se indico --cuda pero no se detecto ninguna GPU NVIDIA (nvidia-smi no disponible)."],
        )

    use_cuda_path = gpu is not None and not force_cpu
    if use_cuda_path and gpu is not None:
        tag = choose_cuda_tag(gpu.cuda_version)
        if tag is None:
            message = (
                f"El driver NVIDIA reporta CUDA {gpu.cuda_version_raw or 'desconocida'}, anterior a CUDA 12.1. "
                "Actualiza el driver NVIDIA para poder instalar torch con CUDA."
            )
            if force_cuda:
                return InstallPlan(
                    gpu=gpu,
                    installed_torch=installed_torch,
                    torch_action="error",
                    requirements_command=requirements_command,
                    notes=[message],
                )
            warnings.append(message + " Se usara torch CPU.")
        else:
            desired = f"{TORCH_VERSION}+{tag}"
            runtime_ok = bool(
                cuda_runtime and cuda_runtime.get("ok") and cuda_runtime.get("cuda_available")
            )
            if runtime_ok:
                runtime_torch = cuda_runtime.get("torch") or installed_torch
                build = cuda_runtime.get("torch_cuda_build") or "desconocido"
                devices = cuda_runtime.get("device_count")
                notes.append(
                    f"torch {runtime_torch} ya usa CUDA correctamente en este equipo "
                    f"(build CUDA {build}"
                    + (f", {devices} GPU(s)" if devices else "")
                    + "); se conserva sin reinstalar."
                )
                return InstallPlan(
                    gpu=gpu,
                    installed_torch=installed_torch,
                    torch_action="keep",
                    requirements_command=requirements_command,
                    notes=notes,
                    warnings=warnings,
                    torch_runtime=cuda_runtime,
                )
            if installed_torch == desired and cuda_runtime is None:
                notes.append(f"torch {installed_torch} ya esta instalado con CUDA ({tag}); no se modifica.")
                return InstallPlan(
                    gpu=gpu,
                    installed_torch=installed_torch,
                    torch_action="keep",
                    cuda_tag=tag,
                    requirements_command=requirements_command,
                    notes=notes,
                    warnings=warnings,
                )
            notes.append(
                f"GPU NVIDIA detectada: se instalara torch {desired} desde el indice CUDA {tag} "
                f"(el driver reporta CUDA {gpu.cuda_version_raw or 'desconocida'}; las builds cu130 "
                "sirven para toda la familia CUDA 13.x)."
            )
            if installed_torch:
                if cuda_runtime is not None and cuda_runtime.get("ok"):
                    notes.append(
                        f"torch instalado actualmente: {installed_torch} "
                        f"(build CUDA {cuda_runtime.get('torch_cuda_build') or 'ninguna'}, "
                        "torch.cuda.is_available()=False; sera reemplazado por la version CUDA)."
                    )
                elif cuda_runtime is not None and cuda_runtime.get("error"):
                    notes.append(
                        f"torch instalado actualmente: {installed_torch} (la sonda de CUDA fallo: "
                        f"{cuda_runtime.get('error')}; sera reinstalado como version CUDA)."
                    )
                else:
                    notes.append(f"torch instalado actualmente: {installed_torch} (sera reemplazado por la version CUDA).")
            if gpu.total_memory_mb is not None and gpu.total_memory_mb < 5500:
                warnings.append(
                    f"La GPU tiene ~{gpu.total_memory_mb} MiB de VRAM; Moondream2 completo en GPU "
                    "requiere idealmente ~6-8 GiB. Si aparece OOM, usa --device cpu."
                )
            torch_command = pip + [
                f"torch=={desired}",
                "--index-url",
                PYTORCH_INDEX_URL.format(tag=tag),
                "--extra-index-url",
                PYPI_SIMPLE_URL,
                "--upgrade",
            ]
            return InstallPlan(
                gpu=gpu,
                installed_torch=installed_torch,
                torch_action="install_cuda",
                cuda_tag=tag,
                torch_command=torch_command,
                requirements_command=requirements_command,
                notes=notes,
                warnings=warnings,
            )

    # Ruta CPU
    if installed_torch is not None:
        has_cuda_suffix = "+cu" in installed_torch.lower()
        if force_cpu and has_cuda_suffix:
            notes.append(f"Se indico --cpu: se reemplazara torch {installed_torch} por la version CPU.")
            torch_command = pip + [
                f"torch=={TORCH_VERSION}+cpu",
                "--index-url",
                PYTORCH_INDEX_URL.format(tag="cpu"),
                "--extra-index-url",
                PYPI_SIMPLE_URL,
                "--upgrade",
            ]
            return InstallPlan(
                gpu=gpu,
                installed_torch=installed_torch,
                torch_action="install_cpu",
                cuda_tag="cpu",
                torch_command=torch_command,
                requirements_command=requirements_command,
                notes=notes,
                warnings=warnings,
            )
        notes.append(f"torch {installed_torch} ya esta instalado; no se toca (se usara CPU).")
        return InstallPlan(
            gpu=gpu,
            installed_torch=installed_torch,
            torch_action="keep",
            cuda_tag=None,
            requirements_command=requirements_command,
            notes=notes,
            warnings=warnings,
        )

    notes.append(
        f"No se encontro torch instalado y no hay GPU NVIDIA utilizable: se instalara torch "
        f"{TORCH_VERSION}+cpu."
    )
    torch_command = pip + [
        f"torch=={TORCH_VERSION}+cpu",
        "--index-url",
        PYTORCH_INDEX_URL.format(tag="cpu"),
        "--extra-index-url",
        PYPI_SIMPLE_URL,
        "--upgrade",
    ]
    return InstallPlan(
        gpu=gpu,
        installed_torch=None,
        torch_action="install_cpu",
        cuda_tag="cpu",
        torch_command=torch_command,
        requirements_command=requirements_command,
        notes=notes,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Presentacion y ejecucion
# ---------------------------------------------------------------------------
def _display_command(cmd: list[str]) -> str:
    return " ".join(f'"{part}"' if any(ch in part for ch in ' \t"') else part for part in cmd)


def print_plan(plan: InstallPlan, python_exe: str = sys.executable) -> None:
    print("=" * 78)
    print("Plan de instalacion - Moondream2 (modelo complementario)")
    print("=" * 78)
    print(f"Python           : {platform.python_version()} ({python_exe})")
    if plan.gpu is not None:
        print(f"GPU NVIDIA       : {plan.gpu.display_name}")
        if plan.gpu.total_memory_mb is not None:
            print(f"  VRAM           : {plan.gpu.total_memory_mb} MiB (~{plan.gpu.total_memory_mb / 1024:.1f} GiB)")
        if plan.gpu.driver_version:
            print(f"  Driver         : {plan.gpu.driver_version}")
        if plan.gpu.cuda_version_raw:
            print(f"  CUDA (driver)  : {plan.gpu.cuda_version_raw}")
        else:
            print("  CUDA (driver)  : no detectada (se asumira cu126)")
    else:
        print("GPU NVIDIA       : no detectada (nvidia-smi no disponible o sin GPU)")
    print(f"torch instalado  : {plan.installed_torch or '(ninguno)'}")

    action_labels = {
        "keep": "conservar torch actual",
        "install_cuda": f"instalar torch CUDA ({plan.cuda_tag})",
        "install_cpu": "instalar torch CPU",
        "error": "ERROR: no se puede continuar",
    }
    print(f"Accion torch     : {action_labels.get(plan.torch_action, plan.torch_action)}")
    if plan.cuda_tag:
        print(f"Indice PyTorch   : {PYTORCH_INDEX_URL.format(tag=plan.cuda_tag)}")
    print(f"Requirements     : {REQUIREMENTS_PATH}")
    print("-" * 78)
    for note in plan.notes:
        print(f"[INFO] {note}")
    for warning in plan.warnings:
        print(f"[AVISO] {warning}")
    print("-" * 78)
    print("Comandos que se ejecutarian:")
    step = 1
    if plan.torch_action == "error":
        print("  (ninguno: revisa el error anterior)")
    else:
        if plan.torch_command:
            print(f"  {step}) {_display_command(plan.torch_command)}")
            step += 1
        print(f"  {step}) {_display_command(plan.requirements_command)}")
    print("=" * 78)


def run_command(cmd: list[str]) -> int:
    print(f"\n>>> {_display_command(cmd)}", flush=True)
    try:
        return int(subprocess.run(cmd).returncode)
    except KeyboardInterrupt:
        print("\nInstalacion cancelada por el usuario.", file=sys.stderr)
        return 130
    except OSError as exc:
        print(f"ERROR: no se pudo ejecutar el comando: {exc}", file=sys.stderr)
        return 1


VERIFY_CODE = r"""
import importlib, json
res = {}
try:
    import torch
    res["torch"] = torch.__version__
    res["torch_cuda_build"] = getattr(getattr(torch, "version", None), "cuda", None)
    available = bool(torch.cuda.is_available())
    res["cuda_available"] = available
    res["cuda_device_count"] = int(torch.cuda.device_count()) if available else 0
    if available:
        res["cuda_device"] = torch.cuda.get_device_name(0)
        try:
            major, minor = torch.cuda.get_device_capability(0)
            res["cuda_capability"] = "sm_%d%d" % (major, minor)
        except Exception:
            res["cuda_capability"] = None
    else:
        res["cuda_device"] = None
        res["cuda_capability"] = None
except Exception as exc:
    res["torch"] = "ERROR: %s: %s" % (type(exc).__name__, exc)
    res["torch_cuda_build"] = None
    res["cuda_available"] = False
    res["cuda_device_count"] = 0
    res["cuda_device"] = None
    res["cuda_capability"] = None
for mod in ("transformers", "peft", "accelerate", "tokenizers", "safetensors", "huggingface_hub", "PIL", "numpy", "fastapi", "uvicorn", "multipart"):
    try:
        m = importlib.import_module(mod)
        res[mod] = getattr(m, "__version__", "ok")
    except Exception as exc:
        res[mod] = "FALTA: %s" % type(exc).__name__
print(json.dumps(res, ensure_ascii=False))
"""


def verify_installation(expect_cuda: bool) -> bool:
    print("\n" + "=" * 78)
    print("Verificacion de la instalacion")
    print("=" * 78)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", VERIFY_CODE],
            capture_output=True,
            text=True,
            timeout=180,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        print(f"[AVISO] No se pudo ejecutar la verificacion: {exc}")
        return False
    raw = (proc.stdout or "").strip().splitlines()
    data = None
    for line in reversed(raw):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
                break
            except Exception:
                pass
    if data is None:
        print(f"[AVISO] La verificacion no devolvio JSON. stderr: {(proc.stderr or '').strip()[:500]}")
        return False
    for key, value in data.items():
        print(f"  {key:<18}: {value}")
    torch_ok = not str(data.get("torch", "")).startswith("ERROR")
    cuda_available = bool(data.get("cuda_available"))
    torch_cuda_build = data.get("torch_cuda_build")
    print("-" * 78)
    if not torch_ok:
        print("[AVISO] torch no se pudo importar; revisa el error de arriba.")
    elif expect_cuda and not cuda_available:
        detail = f" (build CUDA de torch: {torch_cuda_build})" if torch_cuda_build else ""
        print(
            f"[AVISO] Se esperaba CUDA pero torch.cuda.is_available() es False{detail}. "
            "Reinicia la terminal, verifica el driver NVIDIA (nvidia-smi) o ejecuta de nuevo "
            "el instalador; la interfaz web mostrara el diagnostico en /api/health."
        )
    elif cuda_available:
        dev = data.get("cuda_device")
        cap = data.get("cuda_capability")
        count = data.get("cuda_device_count")
        build = torch_cuda_build or "desconocido"
        extra = f", {cap}" if cap else ""
        print(
            f"[OK] CUDA disponible: {dev}{extra} | build CUDA de torch: {build}"
            + (f" | {count} GPU(s)" if count else "")
        )
    else:
        print("[OK] torch listo en CPU (sin CUDA disponible).")
    missing = [k for k, v in data.items() if isinstance(v, str) and v.startswith("FALTA")]
    if missing:
        print(f"[AVISO] Modulos que no se pudieron importar: {', '.join(missing)}")
        return False
    return torch_ok


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="instalar_dependencias.py",
        description=(
            "Detecta GPU NVIDIA/CUDA y elige automaticamente torch CPU o CUDA, "
            "luego instala requirements.txt (incluye FastAPI para la interfaz web)."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Solo muestra el plan y los comandos, sin instalar")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true", help="Fuerza el plan CPU (ignora la GPU aunque exista)")
    group.add_argument("--cuda", action="store_true", help="Exige GPU NVIDIA y torch CUDA (error si no hay GPU)")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if not REQUIREMENTS_PATH.is_file():
        print(f"ERROR: no se encontro {REQUIREMENTS_PATH}", file=sys.stderr)
        return 1

    gpu = detect_gpu()
    installed = installed_torch_version()
    cuda_runtime: Optional[dict[str, Any]] = None
    if gpu is not None and installed is not None and not args.cpu:
        print("Comprobando si el torch instalado ya usa CUDA en este equipo...", flush=True)
        cuda_runtime = probe_torch_cuda_runtime()
    plan = build_plan(
        gpu,
        installed,
        python_exe=sys.executable,
        requirements_path=REQUIREMENTS_PATH,
        force_cpu=args.cpu,
        force_cuda=args.cuda,
        cuda_runtime=cuda_runtime,
    )
    print_plan(plan, python_exe=sys.executable)

    if plan.torch_action == "error":
        return 1

    if args.dry_run:
        print("\n[DRY-RUN] No se ejecuto ningun comando.")
        return 0

    steps: list[tuple[str, list[str]]] = []
    if plan.torch_command:
        steps.append(("torch", plan.torch_command))
    steps.append(("requirements", plan.requirements_command))

    for step_name, cmd in steps:
        rc = run_command(cmd)
        if rc != 0:
            print(f"\nERROR: fallo la instalacion de {step_name} (codigo {rc}).", file=sys.stderr)
            if step_name == "torch" and plan.torch_action == "install_cuda":
                print(
                    "Sugerencia: revisa tu conexion y el driver NVIDIA, o ejecuta "
                    "`python instalar_dependencias.py --cpu` para usar CPU.",
                    file=sys.stderr,
                )
            return rc

    expect_cuda = plan.torch_action == "install_cuda" or (
        plan.torch_action == "keep"
        and gpu is not None
        and not args.cpu
        and installed is not None
        and (
            "+cu" in installed.lower()
            or bool(cuda_runtime and cuda_runtime.get("cuda_available"))
        )
    )
    ok = verify_installation(expect_cuda=expect_cuda)
    print("\nInstalacion finalizada." if ok else "\nInstalacion finalizada con advertencias (revisa los mensajes de arriba).")
    print("Siguiente paso: python infer_moondream2.py --image tu_imagen.jpg")
    print("Interfaz web  : python web_moondream2.py")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
