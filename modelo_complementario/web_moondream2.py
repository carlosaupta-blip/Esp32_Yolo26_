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
- GET /api/health        : estado del modelo/servidor.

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
import math
import sys
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import moondream_engine as md

UI_PATH = _SCRIPT_DIR / "web_ui.html"
DEFAULT_MAX_UPLOAD_MB = 20
DEFAULT_MAX_TOKENS_LIMIT = 512
MAX_PROMPT_CHARS = 2000

try:
    import uvicorn
    from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
    from fastapi.responses import HTMLResponse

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
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB
    max_tokens_limit: int = DEFAULT_MAX_TOKENS_LIMIT


class _RequestError(ValueError):
    """Error de validacion de la peticion (se responde 400)."""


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


def create_app(settings: Optional[WebSettings] = None, engine: Optional[md.MoondreamEngine] = None) -> "FastAPI":
    """Crea la aplicacion FastAPI.

    Si `engine` se pasa ya cargado, se usa tal cual (el llamador se encarga de
    cerrarlo). Si es None, el lifespan crea y carga un motor al iniciar y lo
    cierra al apagar.
    """
    check_web_dependencies()
    settings = settings or WebSettings()
    max_upload_bytes = int(settings.max_upload_mb) * 1024 * 1024
    ui_html = UI_PATH.read_text(encoding="utf-8") if UI_PATH.is_file() else (
        "<h1>Moondream2</h1><p>Falta el archivo web_ui.html junto a web_moondream2.py.</p>"
    )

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
            )
            await asyncio.to_thread(eng.load)
            app_instance.state.engine = eng
            app_instance.state.owns_engine = True
        else:
            app_instance.state.owns_engine = False
        try:
            yield
        finally:
            if getattr(app_instance.state, "owns_engine", False) and app_instance.state.engine is not None:
                await asyncio.to_thread(app_instance.state.engine.close)

    app = FastAPI(
        title="Moondream2 local",
        description="Inferencia local de Moondream2 + adaptador LoRA (CPU o GPU CUDA).",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.started_at = None
    app.state.owns_engine = False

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

    async def _run_inference(
        pil_image: Any,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        compare_base: bool,
    ) -> tuple[dict[str, Any], str, float]:
        eng: Optional[md.MoondreamEngine] = app.state.engine
        if eng is None or not eng.loaded:
            raise HTTPException(
                status_code=503,
                detail="El modelo aun se esta cargando. Intenta de nuevo en unos segundos.",
            )
        try:
            prompt_clean = _validate_request(prompt, max_tokens, temperature, top_p, settings.max_tokens_limit)
        except _RequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        started = time.perf_counter()
        try:
            result = await asyncio.to_thread(
                eng.infer,
                pil_image,
                prompt_clean,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                compare_base=compare_base,
                stream=False,
            )
        except Exception as exc:
            http_exc = _http_error_from_exception(exc, eng)
            if http_exc.status_code >= 500:
                traceback.print_exc()
            raise http_exc from exc
        wall_seconds = time.perf_counter() - started
        return result, prompt_clean, wall_seconds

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
        eng: Optional[md.MoondreamEngine] = app.state.engine
        payload: dict[str, Any] = (
            eng.health() if eng is not None else {"status": "starting", "loaded": False, "adapter_loaded": False}
        )
        started_at = app.state.started_at
        payload["uptime_seconds"] = round(time.time() - started_at, 1) if started_at else payload.get("uptime_seconds")
        payload["server"] = {
            "max_upload_mb": settings.max_upload_mb,
            "max_tokens_limit": settings.max_tokens_limit,
            "compare_base_default": False,
        }
        payload["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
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

        result, prompt_clean, wall_seconds = await _run_inference(
            pil_image, prompt, max_tokens, temperature, top_p, seed, compare_base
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
            "Servidor web local de Moondream2 + adaptador LoRA. Carga el modelo una sola vez "
            "y expone la interfaz en / y la API en /api/infer y /api/infer/raw."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="Interfaz de red (usa 0.0.0.0 para LAN/ESP32)")
    parser.add_argument("--port", type=_port_int, default=8000, help="Puerto HTTP")
    parser.add_argument("--adapter", default=None, help="ZIP o carpeta del adaptador LoRA (por defecto se busca solo)")
    parser.add_argument("--no-adapter", action="store_true", help="Usar solo el modelo base, sin adaptador LoRA")
    parser.add_argument("--extract-dir", type=Path, default=None, help="Carpeta destino para extraer el ZIP del adaptador")
    parser.add_argument("--model-dir", type=Path, default=md.default_model_dir(), help="Carpeta local del modelo base")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto", help="auto elige CUDA si hay GPU disponible"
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

    settings = WebSettings(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        adapter=args.adapter,
        extract_dir=args.extract_dir,
        device=args.device,
        use_adapter=not args.no_adapter,
        max_upload_mb=args.max_upload_mb,
        max_tokens_limit=args.max_tokens_limit,
    )

    print("Iniciando servidor web de Moondream2 (modelo complementario)...", flush=True)
    print("Cargando el modelo una sola vez antes de aceptar peticiones (puede tardar unos minutos)...", flush=True)
    engine = md.MoondreamEngine(
        model_dir=settings.model_dir,
        adapter=settings.adapter,
        extract_dir=settings.extract_dir,
        device=settings.device,
        use_adapter=settings.use_adapter,
    )
    try:
        engine.load()
    except Exception as exc:
        if md.is_oom_error(exc):
            print(f"ERROR: {md.oom_message(engine.device_info)}", file=sys.stderr)
        elif isinstance(exc, md.DependencyError):
            print(f"ERROR: {exc}\nInstala con: {_SCRIPT_DIR / 'instalar_dependencias.py'}", file=sys.stderr)
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        engine.close()
        return 1

    app = create_app(settings, engine=engine)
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
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
