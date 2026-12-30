#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interfaz web local (FastAPI) para Moondream2 + adaptador LoRA.

- Carga el modelo UNA sola vez al iniciar el servidor y lo reutiliza en todas
  las peticiones (la inferencia se ejecuta en un hilo aparte para no bloquear
  el event loop; las peticiones se serializan dentro del motor con un lock).
- Interfaz en GET / (archivo web_ui.html).
- POST /api/infer        : multipart/form-data con la imagen y parametros.
- POST /api/infer/raw    : bytes crudos de la imagen en el body (ideal para ESP32)
                           + parametros por query string.
- GET /api/health        : estado del modelo/servidor (incluye `cuda`, `config` e `inference`,
                           con el avance confirmado por el servidor de la inferencia en curso).
- GET /api/config        : configuracion actual (dispositivo, carpeta del modelo, CUDA).
- POST /api/config       : cambia dispositivo (`auto`/`cpu`/`cuda`) y/o carpeta del
                           modelo; recarga el modelo de forma segura y guarda la
                           eleccion en `web_config.json`.

Uso:
    python web_moondream2.py
    python web_moondream2.py --host 0.0.0.0 --port 8000   # accesible desde LAN/ESP32

Ejemplo ESP32 (JPEG/PNG crudo):
    curl -X POST "http://IP_DEL_PC:8000/api/infer/raw?prompt=Describe%20la%20imagen&max_tokens=64" \\
         -H "Content-Type: image/jpeg" --data-binary "@foto.jpg"
"""

from __future__ import annotations

import argparse
import asyncio
import faulthandler
import functools
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import moondream_engine as md

UI_PATH = _SCRIPT_DIR / "web_ui.html"
DEFAULT_CONFIG_PATH = _SCRIPT_DIR / "web_config.json"
# Diagnostico local (ignorados en git): eventos del servidor y volcado de crashes nativos.
DEFAULT_EVENT_LOG_PATH = _SCRIPT_DIR / "server_web.log"
DEFAULT_CRASH_LOG_PATH = _SCRIPT_DIR / "server_crash.log"
DEFAULT_MAX_UPLOAD_MB = 20
DEFAULT_MAX_TOKENS_LIMIT = 512
MAX_PROMPT_CHARS = 2000
VALID_DEVICES = ("auto", "cpu", "cuda")
INFER_PREVIEW_CHARS = 280

_LOG_LOCK = threading.Lock()
_CRASH_LOG_HANDLE: Optional[Any] = None


def _write_event_log(path: Optional[Path], message: str) -> None:
    """Escribe una linea con fecha a `path` (si existe) sin fallar si el disco falla."""
    if path is None:
        return
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n"
    try:
        with _LOG_LOCK:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line)
    except OSError:
        pass


def _enable_crash_log(path: Path) -> Optional[Any]:
    """Activa faulthandler para dejar rastro de crashes nativos (segfault, abort, etc.)."""
    global _CRASH_LOG_HANDLE
    try:
        handle = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return None
    try:
        handle.write(f"\n=== Inicio del servidor web {time.strftime('%Y-%m-%d %H:%M:%S')} (pid {os.getpid()}) ===\n")
        handle.flush()
        faulthandler.enable(file=handle, all_threads=True)
    except Exception:
        try:
            handle.close()
        except OSError:
            pass
        return None
    _CRASH_LOG_HANDLE = handle
    return handle

try:
    import uvicorn
    from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse

    WEB_IMPORT_ERROR: Optional[BaseException] = None
except Exception as _exc:  # se informa con un mensaje claro al ejecutar
    WEB_IMPORT_ERROR = _exc


def check_web_dependencies() -> None:
    md.check_dependencies()
    if WEB_IMPORT_ERROR is not None:
        raise md.DependencyError(
            f"Faltan dependencias web ({type(WEB_IMPORT_ERROR).__name__}: {WEB_IMPORT_ERROR})."
        )
    try:
        import multipart  # noqa: F401
    except Exception as exc:
        raise md.DependencyError(f"Falta python-multipart para los formularios multipart: {exc}") from exc


@dataclass
class WebSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    model_dir: Optional[Path] = None
    adapter: Optional[str] = None
    extract_dir: Optional[Path] = None
    device: str = "auto"
    use_adapter: bool = True
    dtype: str = "auto"
    debug_cuda: bool = False
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB
    max_tokens_limit: int = DEFAULT_MAX_TOKENS_LIMIT


class _RequestError(ValueError):
    """Error de validacion de la peticion (se responde 400)."""


class _ReloadError(RuntimeError):
    """Fallo controlado al recargar el modelo (incluye el codigo HTTP sugerido)."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


def normalize_device(value: Any) -> str:
    """Devuelve 'auto', 'cpu' o 'cuda'; lanza ValueError si no es valido."""
    text = str(value if value is not None else "").strip().lower()
    if text not in VALID_DEVICES:
        raise ValueError(f"Dispositivo invalido: {value!r}. Usa auto, cpu o cuda.")
    return text


def parse_model_dir(value: Any) -> Path:
    """Normaliza una ruta de carpeta de modelo (admite ~ y variables de entorno)."""
    if value is None:
        return md.default_model_dir()
    text = str(value).strip()
    if not text:
        return md.default_model_dir()
    text = os.path.expandvars(text)
    try:
        path = Path(text).expanduser().resolve()
    except OSError as exc:
        raise ValueError(f"Ruta de modelo invalida: {value!r} ({exc}).") from exc
    if path.exists() and not path.is_dir():
        raise ValueError(f"La ruta del modelo existe pero no es una carpeta: {path}")
    return path


def _safe_model_dir(value: Any) -> Path:
    try:
        return parse_model_dir(value)
    except ValueError:
        return md.default_model_dir()


def load_saved_web_config(path: Optional[Path] = None) -> dict[str, Any]:
    """Lee `web_config.json`; devuelve {} si no existe o esta corrupto."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        raw = json.loads(raw_text)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    saved: dict[str, Any] = {}
    if "device" in raw:
        try:
            saved["device"] = normalize_device(raw.get("device"))
        except ValueError:
            pass
    if "model_dir" in raw:
        try:
            raw_dir = raw.get("model_dir")
            if raw_dir is not None and str(raw_dir).strip():
                saved["model_dir"] = str(parse_model_dir(raw_dir))
        except ValueError:
            pass
    return saved


def save_web_config(config: dict[str, Any], path: Optional[Path] = None) -> Path:
    """Guarda la configuracion de forma atomica en `web_config.json`."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    payload = {
        "device": normalize_device(config.get("device", "auto")),
        "model_dir": str(parse_model_dir(config.get("model_dir"))),
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = config_path.with_name(config_path.name + ".tmp")
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, config_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
    return config_path


def _validate_request(prompt: str, max_tokens: int, temperature: float, top_p: float, limit: int) -> str:
    prompt_clean = str(prompt or "").strip()
    if not prompt_clean:
        raise _RequestError("El prompt no puede estar vacio.")
    if len(prompt_clean) > MAX_PROMPT_CHARS:
        raise _RequestError(f"El prompt es demasiado largo (maximo {MAX_PROMPT_CHARS} caracteres).")
    if max_tokens < 1:
        raise _RequestError("max_tokens debe ser mayor que 0.")
    if max_tokens > limit:
        raise _RequestError(f"max_tokens no puede superar {limit} en la interfaz web.")
    if not math.isfinite(temperature) or temperature < 0:
        raise _RequestError("temperature debe ser un numero >= 0.")
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise _RequestError("top_p debe estar en el rango (0, 1].")
    return prompt_clean


def _http_error_from_exception(exc: Exception, engine: Optional[md.MoondreamEngine]) -> HTTPException:
    if isinstance(exc, _RequestError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, md.DependencyError):
        return HTTPException(status_code=503, detail=str(exc))
    if md.is_oom_error(exc):
        device_info = engine.device_info if engine is not None else None
        return HTTPException(status_code=507, detail=md.oom_message(device_info))
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Fallo la inferencia: {type(exc).__name__}: {exc}")


def create_app(
    settings: Optional[WebSettings] = None,
    engine: Optional[md.MoondreamEngine] = None,
    config_path: Optional[Path] = None,
    engine_executor: Optional[ThreadPoolExecutor] = None,
) -> "FastAPI":
    """Crea la aplicacion FastAPI.

    Si `engine` se pasa ya cargado, se usa tal cual hasta que una recarga lo
    reemplace; el lifespan cierra el motor activo al apagar en cualquier caso.
    Si es None, el lifespan crea y carga un motor al iniciar.

    Todo el ciclo del motor (cargar, inferir, recargar, cerrar) se ejecuta en un
    unico hilo dedicado (`engine_executor` con max_workers=1) para evitar cambios
    de hilo entre la carga CUDA y la inferencia.
    """
    check_web_dependencies()
    settings = settings or WebSettings()
    try:
        settings.device = normalize_device(settings.device)
    except ValueError:
        settings.device = "auto"
    max_upload_bytes = int(settings.max_upload_mb) * 1024 * 1024
    ui_html = UI_PATH.read_text(encoding="utf-8") if UI_PATH.is_file() else (
        "<h1>Moondream2</h1><p>Falta el archivo web_ui.html junto a web_moondream2.py.</p>"
    )
    resolved_config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    owns_executor = engine_executor is None
    if engine_executor is None:
        engine_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moondream-engine")

    async def _run_engine(func: Any, *args: Any, **kwargs: Any) -> Any:
        """Ejecuta una operacion del motor siempre en el mismo hilo dedicado."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(engine_executor, functools.partial(func, *args, **kwargs))

    @asynccontextmanager
    async def lifespan(app_instance: "FastAPI"):
        app_instance.state.started_at = time.time()
        if app_instance.state.engine is None:
            eng = md.MoondreamEngine(
                model_dir=settings.model_dir,
                adapter=settings.adapter,
                extract_dir=settings.extract_dir,
                device=settings.device,
                use_adapter=settings.use_adapter,
                log=_log_event,
                dtype=settings.dtype,
                debug_cuda=settings.debug_cuda,
            )
            await _run_engine(eng.load)
            app_instance.state.engine = eng
        try:
            yield
        finally:
            current_engine = app_instance.state.engine
            if current_engine is not None:
                try:
                    await _run_engine(current_engine.close)
                except Exception:
                    traceback.print_exc()
                app_instance.state.engine = None
            if owns_executor:
                engine_executor.shutdown(wait=True)

    app = FastAPI(
        title="Moondream2 local",
        description="Inferencia local de Moondream2 (base, adaptador LoRA o fusionado) en CPU o GPU CUDA.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.engine_executor = engine_executor
    app.state.owns_engine_executor = owns_executor
    app.state.started_at = None
    app.state.reloading = False
    app.state.last_reload_error = None
    app.state.config_path = resolved_config_path
    app.state.engine_gate = asyncio.Lock()
    app.state.config_lock = asyncio.Lock()
    # Estado de la inferencia en curso, compartido entre el hilo que ejecuta el
    # motor (callbacks de streaming) y el event loop (/api/health).
    app.state.inference_lock = threading.Lock()
    app.state.inference = {
        "pending": 0,
        "active": False,
        "started_at": None,
        "device": None,
        "pass": None,
        "pass_index": 0,
        "total_passes": 1,
        "generated_chars": 0,
        "preview": "",
        "completed": 0,
        "failed": 0,
        "last_duration_seconds": None,
        "last_finished_at": None,
        "last_ok": None,
    }
    # Ruta del log de eventos del servidor; main() la activa (None en pruebas).
    app.state.event_log_path = None

    def _log_event(message: str, *, error: bool = False) -> None:
        if error:
            print(message, file=sys.stderr, flush=True)
        else:
            print(message, flush=True)
        _write_event_log(getattr(app.state, "event_log_path", None), message)

    # ------------------------------------------------------------------
    # Utilidades internas
    # ------------------------------------------------------------------
    async def _read_upload_limited(upload: UploadFile) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"La imagen supera el limite de {settings.max_upload_mb} MB "
                        f"({total / (1024 * 1024):.1f} MB recibidos)."
                    ),
                )
            chunks.append(chunk)
        return b"".join(chunks)

    async def _read_raw_body_limited(request: Request) -> bytes:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"La imagen supera el limite de {settings.max_upload_mb} MB.",
                    )
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"La imagen supera el limite de {settings.max_upload_mb} MB "
                        f"({total / (1024 * 1024):.1f} MB recibidos)."
                    ),
                )
            chunks.append(chunk)
        return b"".join(chunks)

    def _progress_callbacks() -> tuple[Any, Any]:
        """Callbacks que el motor invoca desde su hilo para reportar avance real."""

        def on_step(event: dict[str, Any]) -> None:
            kind = str(event.get("event") or "")
            with app.state.inference_lock:
                state = app.state.inference
                state["pass"] = event.get("pass")
                state["pass_index"] = int(event.get("index") or 0)
                state["total_passes"] = max(1, int(event.get("total_passes") or 1))
                if kind.endswith("_start"):
                    state["generated_chars"] = 0
                    state["preview"] = ""
            if kind in ("base_start", "adapter_start", "base_result", "adapter_result"):
                extra = ""
                if kind.endswith("_result"):
                    answer = str(event.get("answer") or "")
                    extra = f" chars={len(answer)} seconds={event.get('seconds')}"
                _log_event(
                    f"[Inferencia] {kind} pass={event.get('pass')} "
                    f"{event.get('index')}/{event.get('total_passes')}{extra}"
                )

        def on_chunk(pass_name: str, text: str) -> None:
            if not text:
                return
            with app.state.inference_lock:
                state = app.state.inference
                state["generated_chars"] = int(state["generated_chars"]) + len(text)
                state["preview"] = (str(state["preview"]) + text)[-INFER_PREVIEW_CHARS:]

        return on_step, on_chunk

    def _inference_payload() -> dict[str, Any]:
        with app.state.inference_lock:
            state = dict(app.state.inference)
        now = time.time()
        active = bool(state["active"])
        elapsed = None
        if active and state["started_at"] is not None:
            elapsed = round(max(0.0, now - float(state["started_at"])), 2)
        return {
            "active": active,
            "pending": int(state["pending"]),
            "elapsed_seconds": elapsed,
            "device": state["device"] if active else None,
            "pass": state["pass"] if active else None,
            "pass_index": int(state["pass_index"]) if active else 0,
            "total_passes": int(state["total_passes"]) if active else 0,
            "generated_chars": int(state["generated_chars"]) if active else 0,
            "preview": state["preview"] if active else "",
            "completed": int(state["completed"]),
            "failed": int(state["failed"]),
            "last_duration_seconds": state["last_duration_seconds"],
            "last_ok": state["last_ok"],
        }

    async def _run_inference(
        pil_image: Any,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        compare_base: bool,
        *,
        stream: bool = False,
    ) -> tuple[dict[str, Any], str, float]:
        if app.state.reloading:
            raise HTTPException(
                status_code=503,
                detail="El servidor esta recargando el modelo. Intenta de nuevo en unos segundos.",
            )
        try:
            prompt_clean = _validate_request(prompt, max_tokens, temperature, top_p, settings.max_tokens_limit)
        except _RequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with app.state.inference_lock:
            app.state.inference["pending"] = int(app.state.inference["pending"]) + 1
        entered_gate = False
        wall_seconds = 0.0
        try:
            # El gate impide cerrar el motor mientras una inferencia esta en curso.
            async with app.state.engine_gate:
                entered_gate = True
                with app.state.inference_lock:
                    app.state.inference["pending"] = max(0, int(app.state.inference["pending"]) - 1)
                eng: Optional[md.MoondreamEngine] = app.state.engine
                if app.state.reloading:
                    raise HTTPException(
                        status_code=503,
                        detail="El servidor esta recargando el modelo. Intenta de nuevo en unos segundos.",
                    )
                if eng is None or not eng.loaded:
                    raise HTTPException(
                        status_code=503,
                        detail="El modelo aun se esta cargando. Intenta de nuevo en unos segundos.",
                    )
                device_info = getattr(eng, "device_info", None)
                has_adapter = getattr(eng, "peft_model", None) is not None
                with app.state.inference_lock:
                    app.state.inference.update(
                        {
                            "active": True,
                            "started_at": time.time(),
                            "device": getattr(device_info, "device", None),
                            "pass": None,
                            "pass_index": 0,
                            "total_passes": 2 if (compare_base and has_adapter) else 1,
                            "generated_chars": 0,
                            "preview": "",
                        }
                    )
                started = time.perf_counter()
                ok = False
                device_label = getattr(device_info, "device", None) or "?"
                _log_event(
                    f"[Inferencia] inicio device={device_label} stream={bool(stream)} "
                    f"compare_base={bool(compare_base and has_adapter)} max_tokens={max_tokens} "
                    f"imagen={getattr(pil_image, 'width', '?')}x{getattr(pil_image, 'height', '?')} "
                    f"prompt_chars={len(prompt_clean)}"
                )
                on_step, on_chunk = _progress_callbacks() if stream else (None, None)
                try:
                    result = await _run_engine(
                        eng.infer,
                        pil_image,
                        prompt_clean,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        compare_base=compare_base,
                        stream=stream,
                        on_chunk=on_chunk,
                        on_step=on_step,
                    )
                    ok = True
                except Exception as exc:
                    http_exc = _http_error_from_exception(exc, eng)
                    detail = f"{type(exc).__name__}: {exc}"
                    if http_exc.status_code >= 500:
                        detail += "\n" + traceback.format_exc().rstrip()
                    _log_event(f"[Inferencia] ERROR ({http_exc.status_code}): {detail}", error=True)
                    raise http_exc from exc
                except BaseException as exc:
                    _log_event(
                        f"[Inferencia] ERROR FATAL ({type(exc).__name__}): {exc}\n"
                        + traceback.format_exc().rstrip(),
                        error=True,
                    )
                    raise
                finally:
                    wall_seconds = time.perf_counter() - started
                    with app.state.inference_lock:
                        state = app.state.inference
                        state["active"] = False
                        state["started_at"] = None
                        state["last_duration_seconds"] = round(wall_seconds, 3)
                        state["last_finished_at"] = time.time()
                        state["last_ok"] = ok
                        if ok:
                            state["completed"] = int(state["completed"]) + 1
                        else:
                            state["failed"] = int(state["failed"]) + 1
                    _log_event(
                        f"[Inferencia] fin ok={ok} duracion={wall_seconds:.2f}s device={device_label}"
                    )
        finally:
            if not entered_gate:
                with app.state.inference_lock:
                    app.state.inference["pending"] = max(0, int(app.state.inference["pending"]) - 1)
        return result, prompt_clean, wall_seconds

    def _config_payload() -> dict[str, Any]:
        eng: Optional[md.MoondreamEngine] = app.state.engine
        requested_model_dir = _safe_model_dir(settings.model_dir)
        applied_device = None
        if eng is not None and eng.device_info is not None:
            applied_device = eng.device_info.device
        loaded = bool(eng is not None and eng.loaded)
        if app.state.reloading:
            status = "loading"
        elif loaded:
            status = "ok"
        else:
            status = "loading"
        return {
            "device": settings.device,
            "model_dir": str(requested_model_dir),
            "default_model_dir": str(md.default_model_dir()),
            "devices": list(VALID_DEVICES),
            "applied_device": applied_device,
            "loaded": loaded and not app.state.reloading,
            "status": status,
            "reloading": bool(app.state.reloading),
            "reload_error": app.state.last_reload_error,
            "config_path": str(app.state.config_path),
            "config_saved": app.state.config_path.is_file(),
            "cuda": md.cuda_status(),
            "merged": bool(getattr(eng, "merged_info", None)),
        }

    def _health_payload() -> dict[str, Any]:
        eng: Optional[md.MoondreamEngine] = app.state.engine
        if eng is not None:
            payload: dict[str, Any] = eng.health()
        else:
            payload = {
                "status": "loading",
                "loaded": False,
                "model": md.MODEL_ID,
                "revision": md.MODEL_REVISION,
                "model_dir": str(_safe_model_dir(settings.model_dir)),
                "requested_device": settings.device,
                "cuda_available": False,
                "torch_version": md.pkg_version("torch"),
                "torch_cuda_version": md.torch_cuda_build_version(),
                "cuda": md.cuda_status(),
                "device": None,
                "dtype": None,
                "gpu": None,
                "adapter_loaded": False,
                "adapter": None,
                "merged": False,
                "merged_info": None,
                "loaded_at": None,
                "uptime_seconds": None,
                "versions": md.versions_dict(),
            }
        if app.state.reloading:
            payload["loaded"] = False
            payload["status"] = "loading"
        payload["reloading"] = bool(app.state.reloading)
        payload["reload_error"] = app.state.last_reload_error
        payload["inference"] = _inference_payload()
        started_at = app.state.started_at
        payload["uptime_seconds"] = round(time.time() - started_at, 1) if started_at else payload.get("uptime_seconds")
        payload["server"] = {
            "max_upload_mb": settings.max_upload_mb,
            "max_tokens_limit": settings.max_tokens_limit,
            "compare_base_default": False,
        }
        payload["config"] = _config_payload()
        payload["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return payload

    def _config_error(status_code: int, message: str) -> JSONResponse:
        return JSONResponse(
            status_code=status_code,
            content={"ok": False, "detail": message, "config": _config_payload()},
        )

    async def _reload_engine(new_device: str, new_model_dir: Path) -> md.MoondreamEngine:
        old_device = settings.device
        old_model_dir = settings.model_dir
        # Validacion previa sin tocar el motor actual: si el dispositivo pedido
        # no es utilizable (p. ej. cuda sin GPU), se informa de inmediato.
        try:
            await _run_engine(md.resolve_device, new_device)
        except ValueError as exc:
            raise _ReloadError(str(exc), 400) from exc
        except RuntimeError as exc:
            raise _ReloadError(str(exc), 409) from exc
        except Exception as exc:
            raise _ReloadError(f"No se pudo validar el dispositivo {new_device!r}: {exc}", 409) from exc
        # Preparar la carpeta del modelo (si falta, se descarga) ANTES de cerrar
        # el motor actual, para que un fallo de descarga no deje el servidor sin modelo.
        try:
            await _run_engine(md.ensure_model_dir, new_model_dir)
        except Exception as exc:
            raise _ReloadError(f"No se pudo preparar la carpeta del modelo: {exc}", 500) from exc

        async with app.state.engine_gate:
            old_engine = app.state.engine
            if old_engine is not None:
                try:
                    await _run_engine(old_engine.close)
                except Exception:
                    traceback.print_exc()
            app.state.engine = None
            new_engine = md.MoondreamEngine(
                model_dir=new_model_dir,
                adapter=settings.adapter,
                extract_dir=settings.extract_dir,
                device=new_device,
                use_adapter=settings.use_adapter,
                log=_log_event,
                dtype=settings.dtype,
                debug_cuda=settings.debug_cuda,
            )
            try:
                await _run_engine(new_engine.load)
            except Exception as exc:
                traceback.print_exc()
                try:
                    await _run_engine(new_engine.close)
                except Exception:
                    pass
                restore_note = ""
                try:
                    restored = md.MoondreamEngine(
                        model_dir=old_model_dir,
                        adapter=settings.adapter,
                        extract_dir=settings.extract_dir,
                        device=old_device,
                        use_adapter=settings.use_adapter,
                        log=_log_event,
                        dtype=settings.dtype,
                        debug_cuda=settings.debug_cuda,
                    )
                    await _run_engine(restored.load)
                    app.state.engine = restored
                    restore_note = " Se restauro el modelo con la configuracion anterior."
                except Exception as restore_exc:
                    traceback.print_exc()
                    restore_note = f" No se pudo restaurar la configuracion anterior: {restore_exc}"
                message = f"Fallo la carga del modelo: {type(exc).__name__}: {exc}.{restore_note}"
                raise _ReloadError(message, 500) from exc
            app.state.engine = new_engine
            return new_engine

    def _build_payload(
        result: dict[str, Any],
        prompt: str,
        image_meta: dict[str, Any],
        wall_seconds: float,
    ) -> dict[str, Any]:
        eng: Optional[md.MoondreamEngine] = app.state.engine
        base = result["base"]
        adapter = result["adapter"]
        return {
            "ok": True,
            "answer": result["answer"],
            "base_answer": base["answer"] if base and not base.get("skipped") else None,
            "compare_base": bool(result["compare_base"]),
            "adapter_loaded": bool(result["adapter_loaded"]),
            "merged": bool(getattr(eng, "merged_info", None)),
            "base": base,
            "adapter": adapter,
            "image": image_meta,
            "prompt": prompt,
            "generation": result["generation"],
            "timings": {
                "total_seconds": result["total_seconds"],
                "wall_seconds": round(wall_seconds, 3),
                "base_seconds": base.get("seconds") if base else None,
                "adapter_seconds": adapter.get("seconds") if adapter else None,
            },
            "model": eng.model_info() if eng is not None else None,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    # ------------------------------------------------------------------
    # Rutas
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=ui_html, headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        return _health_payload()

    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        payload = _config_payload()
        payload["ok"] = True
        payload["health"] = _health_payload()
        return payload

    @app.post("/api/config")
    async def api_set_config(request: Request) -> Any:
        if app.state.reloading:
            return _config_error(409, "Ya hay una recarga del modelo en curso. Espera a que termine.")
        try:
            body = await request.json()
        except Exception as exc:
            return _config_error(400, f"El cuerpo debe ser JSON valido: {exc}")
        if not isinstance(body, dict):
            return _config_error(400, "El cuerpo debe ser un objeto JSON con 'device' y/o 'model_dir'.")

        async with app.state.config_lock:
            if app.state.reloading:
                return _config_error(409, "Ya hay una recarga del modelo en curso. Espera a que termine.")
            app.state.last_reload_error = None
            try:
                if "device" in body and body.get("device") is not None:
                    new_device = normalize_device(body.get("device"))
                else:
                    new_device = settings.device
            except ValueError as exc:
                return _config_error(400, str(exc))
            try:
                if "model_dir" in body:
                    new_model_dir = parse_model_dir(body.get("model_dir"))
                else:
                    new_model_dir = parse_model_dir(settings.model_dir)
            except ValueError as exc:
                return _config_error(400, str(exc))

            current_model_dir = _safe_model_dir(settings.model_dir)
            current_engine = app.state.engine
            changed = (new_device != settings.device) or (new_model_dir != current_model_dir)
            if not changed and current_engine is not None and current_engine.loaded:
                payload = _config_payload()
                payload["ok"] = True
                payload["changed"] = False
                payload["message"] = "La configuracion no cambio; no se recargo el modelo."
                return payload

            app.state.reloading = True
            try:
                await _reload_engine(new_device, new_model_dir)
            except _ReloadError as exc:
                message = str(exc)
                app.state.last_reload_error = message
                return _config_error(exc.status_code, message)
            except Exception as exc:
                traceback.print_exc()
                message = f"Error inesperado al recargar el modelo: {type(exc).__name__}: {exc}"
                app.state.last_reload_error = message
                return _config_error(500, message)
            finally:
                app.state.reloading = False

            settings.device = new_device
            settings.model_dir = new_model_dir
            save_warning: Optional[str] = None
            try:
                save_web_config({"device": settings.device, "model_dir": str(new_model_dir)}, app.state.config_path)
            except Exception as exc:
                save_warning = f"No se pudo guardar la configuracion en {app.state.config_path}: {exc}"
                traceback.print_exc()
            payload = _config_payload()
            payload["ok"] = True
            payload["changed"] = True
            if save_warning:
                payload["warning"] = save_warning
                payload["message"] = f"Modelo recargado en {new_device} ({new_model_dir}). Aviso: {save_warning}"
            else:
                payload["message"] = (
                    f"Modelo recargado: dispositivo {new_device} (activo: {payload.get('applied_device')}), "
                    f"carpeta {new_model_dir}. Configuracion guardada."
                )
            payload["health"] = _health_payload()
            return payload

    @app.post("/api/infer")
    async def api_infer(
        image: UploadFile = File(..., description="Imagen a analizar (jpg, png, webp, bmp, gif)"),
        prompt: str = Form(md.DEFAULT_PROMPT, description="Pregunta o instruccion"),
        max_tokens: int = Form(md.DEFAULT_MAX_TOKENS),
        temperature: float = Form(md.DEFAULT_TEMPERATURE),
        top_p: float = Form(md.DEFAULT_TOP_P),
        seed: int = Form(md.DEFAULT_SEED),
        compare_base: bool = Form(False, description="Ejecutar tambien el modelo base sin adaptador"),
    ) -> dict[str, Any]:
        filename = image.filename
        content_type = image.content_type
        try:
            data = await _read_upload_limited(image)
        finally:
            await image.close()
        if not data:
            raise HTTPException(status_code=400, detail="El archivo de imagen esta vacio.")
        try:
            pil_image = md.decode_image_bytes(data, source=filename or "upload")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # La UI web usa streaming para mostrar el avance real (texto parcial) en /api/health.
        result, prompt_clean, wall_seconds = await _run_inference(
            pil_image, prompt, max_tokens, temperature, top_p, seed, compare_base, stream=True
        )
        image_meta = {
            "filename": filename,
            "content_type": content_type,
            "width": pil_image.width,
            "height": pil_image.height,
            "bytes": len(data),
        }
        return _build_payload(result, prompt_clean, image_meta, wall_seconds)

    @app.post("/api/infer/raw")
    async def api_infer_raw(
        request: Request,
        prompt: str = Query(md.DEFAULT_PROMPT, description="Pregunta o instruccion"),
        max_tokens: int = Query(md.DEFAULT_MAX_TOKENS),
        temperature: float = Query(md.DEFAULT_TEMPERATURE),
        top_p: float = Query(md.DEFAULT_TOP_P),
        seed: int = Query(md.DEFAULT_SEED),
        compare_base: bool = Query(False),
    ) -> dict[str, Any]:
        """Recibe los bytes crudos de la imagen en el body (JPEG/PNG/...) desde ESP32 o curl."""
        data = await _read_raw_body_limited(request)
        if not data:
            raise HTTPException(
                status_code=400,
                detail=(
                    "El cuerpo de la peticion esta vacio. Envia los bytes de la imagen "
                    "(JPEG/PNG) como body y el prompt por query string."
                ),
            )
        try:
            pil_image = md.decode_image_bytes(data, source="raw")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        result, prompt_clean, wall_seconds = await _run_inference(
            pil_image, prompt, max_tokens, temperature, top_p, seed, compare_base
        )
        image_meta = {
            "filename": None,
            "content_type": request.headers.get("content-type"),
            "width": pil_image.width,
            "height": pil_image.height,
            "bytes": len(data),
        }
        return _build_payload(result, prompt_clean, image_meta, wall_seconds)

    return app


# ---------------------------------------------------------------------------
# CLI del servidor
# ---------------------------------------------------------------------------
def _positive_int(value: str) -> int:
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"se esperaba un entero, se recibio {value!r}") from exc
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("debe ser mayor que 0")
    return ivalue


def _port_int(value: str) -> int:
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"se esperaba un entero, se recibio {value!r}") from exc
    if not (1 <= ivalue <= 65535):
        raise argparse.ArgumentTypeError("debe estar entre 1 y 65535")
    return ivalue


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="web_moondream2.py",
        description=(
            "Servidor web local de Moondream2 (base, adaptador LoRA o modelo fusionado). "
            "Carga el modelo una sola vez y expone la interfaz en / y la API en /api/infer y /api/infer/raw."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="Interfaz de red (usa 0.0.0.0 para LAN/ESP32)")
    parser.add_argument("--port", type=_port_int, default=8000, help="Puerto HTTP")
    parser.add_argument("--adapter", default=None, help="ZIP o carpeta del adaptador LoRA (por defecto se busca solo)")
    parser.add_argument(
        "--no-adapter",
        action="store_true",
        help="Usar solo el modelo base o fusionado, sin adaptador LoRA",
    )
    parser.add_argument("--extract-dir", type=Path, default=None, help="Carpeta destino para extraer el ZIP del adaptador")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help=(
            "Carpeta local del modelo base o fusionado (por defecto: web_config.json si existe; "
            f"si no, {md.default_model_dir()})"
        ),
    )
    parser.add_argument(
        "--device",
        choices=VALID_DEVICES,
        default=None,
        help=(
            "Dispositivo de inferencia (por defecto: web_config.json si existe; si no, auto: "
            "usa CUDA si torch la detecta)"
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16"),
        default="auto",
        help=(
            "Precision en GPU: auto usa bfloat16 en sm_80+ y float16 en GPUs anteriores; "
            "float16/bfloat16 fuerza una en concreto (util para diagnosticar)"
        ),
    )
    parser.add_argument(
        "--debug-cuda",
        action="store_true",
        help=(
            "Registra en server_web.log cada etapa de prepare_crops/inferencia con sincronizacion CUDA "
            "para localizar crashes nativos (mas lento)"
        ),
    )
    parser.add_argument(
        "--max-upload-mb",
        type=_positive_int,
        default=DEFAULT_MAX_UPLOAD_MB,
        help="Tamano maximo de imagen aceptado por peticion (MB)",
    )
    parser.add_argument(
        "--max-tokens-limit",
        type=_positive_int,
        default=DEFAULT_MAX_TOKENS_LIMIT,
        help="Tope de max_tokens permitido en la API web",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    try:
        check_web_dependencies()
    except md.DependencyError as exc:
        print("ERROR: faltan dependencias para la interfaz web.", file=sys.stderr)
        print(f"  Detalle: {exc}", file=sys.stderr)
        print("Instala las dependencias con:", file=sys.stderr)
        print(f'  "{sys.executable}" "{_SCRIPT_DIR / "instalar_dependencias.py"}"', file=sys.stderr)
        print("o solo las librerias (sin tocar torch):", file=sys.stderr)
        print(f'  "{sys.executable}" -m pip install -r "{_SCRIPT_DIR / "requirements.txt"}"', file=sys.stderr)
        return 2

    # Precedencia: argumento explicito de CLI > web_config.json > valor por defecto.
    saved = load_saved_web_config(DEFAULT_CONFIG_PATH)
    device_source = "por defecto (auto)"
    if args.device is not None:
        device = args.device
        device_source = "argumento --device"
    elif "device" in saved:
        device = saved["device"]
        device_source = f"guardado en {DEFAULT_CONFIG_PATH.name}"
    else:
        device = "auto"
    model_dir_source = "por defecto"
    if args.model_dir is not None:
        model_dir: Optional[Path] = args.model_dir
        model_dir_source = "argumento --model-dir"
    elif "model_dir" in saved:
        model_dir = Path(saved["model_dir"])
        model_dir_source = f"guardado en {DEFAULT_CONFIG_PATH.name}"
    else:
        model_dir = md.default_model_dir()
    settings = WebSettings(
        host=args.host,
        port=args.port,
        model_dir=model_dir,
        adapter=args.adapter,
        extract_dir=args.extract_dir,
        device=device,
        use_adapter=not args.no_adapter,
        dtype=args.dtype,
        debug_cuda=bool(args.debug_cuda),
        max_upload_mb=args.max_upload_mb,
        max_tokens_limit=args.max_tokens_limit,
    )

    # Diagnostico: un crash nativo (segfault/abort de CUDA o torch) deja volcado aqui.
    crash_log = _enable_crash_log(DEFAULT_CRASH_LOG_PATH)
    _write_event_log(
        DEFAULT_EVENT_LOG_PATH,
        f"[Servidor] inicio pid={os.getpid()} python={sys.version.split()[0]} host={args.host} "
        f"port={args.port} device_solicitado={device} dtype_solicitado={args.dtype} "
        f"debug_cuda={bool(args.debug_cuda)} model_dir={model_dir}",
    )
    print("Iniciando servidor web de Moondream2 (modelo complementario)...", flush=True)
    print(f"Dispositivo solicitado : {device} ({device_source})", flush=True)
    print(f"Precision solicitada   : {args.dtype}", flush=True)
    print(f"Diagnostico CUDA       : {'activado (--debug-cuda)' if args.debug_cuda else 'normal'}", flush=True)
    print(f"Carpeta del modelo     : {model_dir} ({model_dir_source})", flush=True)
    print(f"Log de eventos         : {DEFAULT_EVENT_LOG_PATH}", flush=True)
    print(
        f"Log de crashes         : {DEFAULT_CRASH_LOG_PATH}"
        + ("" if crash_log is not None else " (no se pudo abrir)"),
        flush=True,
    )
    print("Cargando el modelo una sola vez antes de aceptar peticiones (puede tardar unos minutos)...", flush=True)

    def _log_engine(message: str) -> None:
        print(message, flush=True)
        _write_event_log(DEFAULT_EVENT_LOG_PATH, message)

    engine_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moondream-engine")
    engine = md.MoondreamEngine(
        model_dir=settings.model_dir,
        adapter=settings.adapter,
        extract_dir=settings.extract_dir,
        device=settings.device,
        use_adapter=settings.use_adapter,
        log=_log_engine,
        dtype=settings.dtype,
        debug_cuda=settings.debug_cuda,
    )
    try:
        # Carga en el MISMO hilo dedicado que luego ejecutara las inferencias.
        engine_executor.submit(engine.load).result()
    except Exception as exc:
        if md.is_oom_error(exc):
            print(f"ERROR: {md.oom_message(engine.device_info)}", file=sys.stderr)
        elif isinstance(exc, md.DependencyError):
            print(f"ERROR: {exc}\nInstala con: {_SCRIPT_DIR / 'instalar_dependencias.py'}", file=sys.stderr)
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        _write_event_log(
            DEFAULT_EVENT_LOG_PATH,
            f"[Servidor] ERROR al cargar el modelo: {type(exc).__name__}: {exc}",
        )
        try:
            engine_executor.submit(engine.close).result()
        except Exception:
            pass
        engine_executor.shutdown(wait=True)
        return 1

    app = create_app(settings, engine=engine, engine_executor=engine_executor)
    app.state.event_log_path = DEFAULT_EVENT_LOG_PATH
    _write_event_log(
        DEFAULT_EVENT_LOG_PATH,
        f"[Servidor] modelo cargado: device={getattr(engine.device_info, 'device', None)} "
        f"dtype={getattr(engine.device_info, 'dtype_name', None)} "
        f"gpu={getattr(engine.device_info, 'gpu_name', None)} "
        f"torch={md.pkg_version('torch')} torch_cuda={md.torch_cuda_build_version()}",
    )
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print("=" * 78)
    print(f"Interfaz web : http://{display_host}:{args.port}/")
    print(f"Salud        : http://{display_host}:{args.port}/api/health")
    print(f"API (form)   : POST http://{display_host}:{args.port}/api/infer")
    print(f"API (raw)    : POST http://{display_host}:{args.port}/api/infer/raw?prompt=Describe%20la%20imagen")
    if args.host in ("0.0.0.0", "::"):
        print(
            "AVISO: escuchando en todas las interfaces de red. Desde el ESP32 usa la IP local de este "
            "equipo (ej. http://192.168.1.50:8000/api/infer/raw) y permite el puerto en el firewall."
        )
    print("Detener: Ctrl+C")
    print("=" * 78, flush=True)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except KeyboardInterrupt:
        pass
    except Exception:
        _write_event_log(DEFAULT_EVENT_LOG_PATH, "[Servidor] error no controlado en uvicorn:\n" + traceback.format_exc())
        raise
    finally:
        try:
            engine_executor.submit(engine.close).result()
        except Exception:
            traceback.print_exc()
        engine_executor.shutdown(wait=True)
        _write_event_log(DEFAULT_EVENT_LOG_PATH, "[Servidor] detenido")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
