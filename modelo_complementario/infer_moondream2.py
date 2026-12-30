#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inferencia local de Moondream2 (revision 2025-06-21) + adaptador LoRA.

Usa el motor compartido `moondream_engine.py`, que:
- detecta automaticamente CUDA si esta disponible (o usa CPU con bfloat16);
- descarga el modelo base oficial una sola vez (sin los GGUF) si falta;
- carga el adaptador PEFT (ZIP o carpeta) sobre el modelo base;
- mantiene el modelo cargado para ejecutar varias inferencias seguidas.

Uso rapido (una imagen):
    python instalar_dependencias.py
    python infer_moondream2.py --image "ruta\\a\\tu\\imagen.jpg"

Varias inferencias con una sola carga del modelo (modo interactivo):
    python infer_moondream2.py --interactive
    python infer_moondream2.py --interactive --image foto.jpg --no-compare-base

Si no se pasa --adapter, se busca moondream2_qlora.zip junto a los scripts, en el
directorio actual y en Descargas. Tambien se acepta una carpeta ya extraida.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import moondream_engine as md


# ---------------------------------------------------------------------------
# Argumentos
# ---------------------------------------------------------------------------
def _positive_int(value: str) -> int:
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"se esperaba un entero, se recibio {value!r}") from exc
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("debe ser mayor que 0")
    return ivalue


def _nonnegative_float(value: str) -> float:
    try:
        fvalue = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"se esperaba un numero, se recibio {value!r}") from exc
    if fvalue < 0:
        raise argparse.ArgumentTypeError("debe ser >= 0")
    return fvalue


def _top_p_float(value: str) -> float:
    try:
        fvalue = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"se esperaba un numero, se recibio {value!r}") from exc
    if not (0.0 < fvalue <= 1.0):
        raise argparse.ArgumentTypeError("debe estar en el rango (0, 1]")
    return fvalue


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="infer_moondream2.py",
        description=(
            "Ejecuta Moondream2 (revision 2025-06-21) + adaptador LoRA en local "
            "(GPU CUDA si hay, si no CPU con bfloat16). Puede comparar la respuesta "
            "base contra la del adaptador o ejecutar varias inferencias con una sola carga."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Ejemplos:\n"
            "  python infer_moondream2.py --image foto.jpg --prompt \"Describe la imagen.\"\n"
            "  python infer_moondream2.py --image foto.jpg --no-compare-base --device auto\n"
            "  python infer_moondream2.py --interactive\n\n"
            "La primera ejecucion descarga ~3.85 GB del modelo base desde Hugging Face "
            "en --model-dir. Si el modelo ya esta en disco, no vuelve a descargarlo."
        ),
    )
    parser.add_argument("--image", default=None, help="Ruta de la imagen local (jpg, png, webp, etc.)")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Modo interactivo: carga el modelo una vez y permite varias inferencias seguidas",
    )
    parser.add_argument("--prompt", default=md.DEFAULT_PROMPT, help="Pregunta o instruccion para el modelo")
    parser.add_argument(
        "--adapter",
        default=None,
        help=(
            "ZIP del adaptador o carpeta que contenga adapter_config.json y "
            "adapter_model.safetensors. Si se omite, se busca moondream2_qlora.zip "
            "junto a los scripts, en el directorio actual y en Descargas."
        ),
    )
    parser.add_argument(
        "--no-adapter",
        action="store_true",
        help="Ignora el adaptador LoRA y usa solo el modelo base o el modelo fusionado",
    )
    parser.add_argument(
        "--extract-dir",
        type=Path,
        default=None,
        help="Carpeta destino para extraer el ZIP del adaptador (opcional)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=md.default_model_dir(),
        help="Carpeta local del snapshot base o del modelo fusionado (si falta el base, se descarga)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Dispositivo de ejecucion: auto elige CUDA si hay GPU NVIDIA disponible",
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
            "Registra cada etapa de prepare_crops/inferencia con sincronizacion CUDA "
            "para localizar crashes nativos (mas lento)"
        ),
    )
    parser.add_argument("--max-tokens", type=_positive_int, default=md.DEFAULT_MAX_TOKENS, help="Maximo de tokens a generar")
    parser.add_argument(
        "--temperature",
        type=_nonnegative_float,
        default=md.DEFAULT_TEMPERATURE,
        help="0.0 = greedy/determinista; mayor que 0 muestrea",
    )
    parser.add_argument("--top-p", type=_top_p_float, default=md.DEFAULT_TOP_P, help="Nucleus sampling (solo si temperature > 0)")
    parser.add_argument("--seed", type=int, default=md.DEFAULT_SEED, help="Semilla para reproducibilidad")
    parser.add_argument(
        "--no-compare-base",
        action="store_true",
        help="Omite la inferencia BASE sin adaptador (mas rapido: una sola pasada)",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Guardar resultados y tiempos en un JSON")
    args = parser.parse_args(argv)
    if not args.interactive and not args.image:
        parser.error("--image es obligatorio (o usa --interactive para el modo interactivo).")
    return args


# ---------------------------------------------------------------------------
# Presentacion y ejecucion
# ---------------------------------------------------------------------------
def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp_path, path)
    return path


def _print_header(engine: md.MoondreamEngine) -> None:
    info = engine.model_info()
    adapter = engine.adapter_info()
    mem_free, mem_total = md.available_memory_bytes()
    if info.get("merged"):
        mode_label = "Moondream2 + LoRA fusionado (sin PEFT)"
    elif adapter:
        mode_label = "Moondream2 + adaptador LoRA"
    else:
        mode_label = "Moondream2 base"
    print("=" * 78)
    print(f"Inferencia local - {mode_label}")
    print("=" * 78)
    if info.get("device") == "cuda":
        dev_label = f"cuda ({info.get('gpu_name')}, {(info.get('vram_bytes') or 0) / (1024 ** 3):.2f} GiB)"
    else:
        dev_label = "cpu"
    print(f"Modelo base    : {info['id']} @ {info['revision']} (dtype={info['dtype']}, device={dev_label})")
    print(f"Directorio     : {info['model_dir']}")
    if adapter:
        print(f"Adaptador      : {adapter['adapter_dir']}")
        print(f"  origen       : {adapter['source']}")
        print(
            f"  LoRA         : r={adapter['r']} | alpha={adapter['lora_alpha']} | "
            f"task_type={adapter['task_type']} | modulos={adapter['modules']} | "
            f"params={adapter['parameters']:,}"
        )
    elif info.get("merged"):
        merged = info.get("merged_info") or {}
        print(
            "Adaptador      : (fusionado en los pesos; sin PEFT"
            + (f", idioma={merged['target_language']}" if merged.get("target_language") else "")
            + ")"
        )
    else:
        print("Adaptador      : (ninguno: solo modelo base)")
    if mem_free is not None and mem_total is not None and info.get("device") != "cuda":
        print(f"RAM disponible : {mem_free / 1e9:.2f} GB de {mem_total / 1e9:.2f} GB")
    print("=" * 78, flush=True)


def _callbacks():
    def on_step(event: dict[str, Any]) -> None:
        kind = event["event"]
        if kind in ("base_start", "adapter_start"):
            title = "BASE (sin adaptador LoRA)" if kind == "base_start" else "CON ADAPTADOR LoRA"
            print("-" * 78)
            print(f"[{event['index']}/{event['total_passes']}] {title}")
            print("  respuesta: ", end="", flush=True)
        elif kind in ("base_result", "adapter_result"):
            answer = event.get("answer") or ""
            print()
            print(f"  tiempo: {event['seconds']:.2f} s | {len(answer)} caracteres")

    def on_chunk(pass_name: str, text: str) -> None:
        print(text, end="", flush=True)

    return on_step, on_chunk


def _generation_dict(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "stream": True,
    }


def run_one(
    engine: md.MoondreamEngine,
    args: argparse.Namespace,
    image_path: Path,
    prompt: str,
    compare_base: bool,
) -> dict[str, Any]:
    image_path = Path(image_path).expanduser().resolve()
    image = md.open_image_file(image_path)
    width, height = image.size

    print("-" * 78)
    print(f"Imagen     : {image_path} ({width}x{height})")
    print(f"Prompt     : {prompt!r}")
    print(
        f"Generacion : max_tokens={args.max_tokens} | temperature={args.temperature} | "
        f"top_p={args.top_p} | seed={args.seed}"
    )
    if engine.peft_model is None:
        mode = "solo modelo base (sin adaptador)"
    elif compare_base:
        mode = "BASE + adaptador LoRA"
    else:
        mode = "solo adaptador LoRA"
    print(f"Modo       : {mode}", flush=True)

    on_step, on_chunk = _callbacks()
    started = time.perf_counter()
    try:
        result = engine.infer(
            image,
            prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            compare_base=compare_base,
            stream=True,
            on_chunk=on_chunk,
            on_step=on_step,
        )
    except BaseException:
        print()
        raise
    elapsed = time.perf_counter() - started

    return {
        "image": {"path": str(image_path), "width": width, "height": height},
        "prompt": prompt,
        "generation": _generation_dict(args),
        "results": {"base": result["base"], "adapter": result["adapter"]},
        "total_seconds": round(elapsed, 3),
    }


def _print_summary(run_data: dict[str, Any], has_adapter: bool) -> None:
    base = run_data["results"]["base"]
    adapter = run_data["results"]["adapter"]
    print("=" * 78)
    print("RESUMEN")
    if has_adapter:
        if base and not base.get("skipped"):
            print(f"BASE (sin adaptador, {base['seconds']:.1f} s):")
            print(textwrap.indent(base["answer"] or "(respuesta vacia)", "  "))
        else:
            print("BASE: omitida (--no-compare-base)")
        if adapter:
            print(f"CON ADAPTADOR LoRA ({adapter['seconds']:.1f} s):")
            print(textwrap.indent(adapter["answer"] or "(respuesta vacia)", "  "))
    else:
        print(f"MODELO BASE ({base['seconds']:.1f} s):")
        print(textwrap.indent(base["answer"] or "(respuesta vacia)", "  "))
    print(f"Tiempo total: {run_data['total_seconds']:.1f} s")
    print("=" * 78, flush=True)


def _build_payload(
    engine: md.MoondreamEngine,
    args: argparse.Namespace,
    runs: list[dict[str, Any]],
    total_seconds: float,
    interactive: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": engine.model_info(),
        "adapter": engine.adapter_info(),
    }
    if interactive:
        payload["generation"] = _generation_dict(args)
        payload["runs"] = runs
    else:
        run_data = runs[0]
        payload["image"] = run_data["image"]
        payload["prompt"] = run_data["prompt"]
        payload["generation"] = _generation_dict(args)
        payload["results"] = run_data["results"]
    payload["total_seconds"] = round(total_seconds, 3)
    payload["versions"] = md.versions_dict()
    return payload


def run_interactive(engine: md.MoondreamEngine, args: argparse.Namespace, compare_base: bool) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    current_image: Optional[Path] = None
    if args.image:
        candidate = Path(args.image).expanduser().resolve()
        if candidate.is_file():
            current_image = candidate
        else:
            print(f"[AVISO] La imagen indicada no existe: {candidate}")

    default_prompt = (args.prompt or "").strip() or md.DEFAULT_PROMPT
    started = time.perf_counter()

    print("=" * 78)
    print("MODO INTERACTIVO: el modelo ya esta cargado y se reutiliza en cada inferencia.")
    print("Escribe 'salir' para terminar. Enter en la imagen reutiliza la ultima.")
    print("=" * 78, flush=True)

    while True:
        try:
            if current_image is not None:
                raw = input(f"\nImagen [{current_image.name}] (Enter = reutilizar, 'salir' = terminar): ").strip()
            else:
                raw = input("\nRuta de la imagen ('salir' para terminar): ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\nSaliendo del modo interactivo.")
            break

        raw = raw.strip().strip('"').strip("'")
        if raw.lower() in ("salir", "exit", "quit", ":q", ":salir"):
            break
        if raw:
            candidate = Path(raw).expanduser()
            try:
                md.open_image_file(candidate)
            except Exception as exc:
                print(f"ERROR: {exc}")
                continue
            current_image = candidate.resolve()
        elif current_image is None:
            print("Debes indicar una ruta de imagen.")
            continue

        eof_after = False
        try:
            raw_prompt = input(f"Prompt [Enter = {default_prompt!r}]: ").strip()
        except EOFError:
            print()
            raw_prompt = ""
            eof_after = True
        except KeyboardInterrupt:
            print("\nSaliendo del modo interactivo.")
            break

        prompt = raw_prompt or default_prompt
        if not prompt:
            print("El prompt no puede estar vacio.")
            continue

        try:
            run_data = run_one(engine, args, current_image, prompt, compare_base)
        except KeyboardInterrupt:
            print("\nInferencia cancelada. El modelo sigue cargado; puedes intentar otra imagen.")
            continue
        except md.DependencyError:
            raise
        except Exception as exc:
            if md.is_oom_error(exc):
                print(f"ERROR: {md.oom_message(engine.device_info)}")
            else:
                print(f"ERROR: {exc}")
            continue

        runs.append(run_data)
        _print_summary(run_data, engine.peft_model is not None)
        if args.output_json is not None:
            path = _write_json(
                args.output_json,
                _build_payload(engine, args, runs, time.perf_counter() - started, interactive=True),
            )
            print(f"Resultados actualizados en: {path}")
        if eof_after:
            break
    return runs


def run(args: argparse.Namespace) -> int:
    engine = md.MoondreamEngine(
        model_dir=args.model_dir,
        adapter=args.adapter,
        extract_dir=args.extract_dir,
        device=args.device,
        use_adapter=not args.no_adapter,
        dtype=args.dtype,
        debug_cuda=bool(args.debug_cuda),
    )
    started = time.perf_counter()
    try:
        engine.load()
        _print_header(engine)
        compare_base = (not args.no_compare_base) and engine.peft_model is not None

        if args.interactive:
            runs = run_interactive(engine, args, compare_base)
            if not runs:
                print("No se ejecuto ninguna inferencia.")
            return 0

        prompt = (args.prompt or "").strip()
        if not prompt:
            raise ValueError("El prompt no puede estar vacio.")
        run_data = run_one(engine, args, Path(args.image), prompt, compare_base)
        _print_summary(run_data, engine.peft_model is not None)
        if args.output_json is not None:
            path = _write_json(
                args.output_json,
                _build_payload(engine, args, [run_data], time.perf_counter() - started, interactive=False),
            )
            print(f"Resultados guardados en: {path}")
        return 0
    except Exception as exc:
        if md.is_oom_error(exc):
            raise RuntimeError(md.oom_message(engine.device_info)) from exc
        raise
    finally:
        engine.close()


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    try:
        md.check_dependencies()
    except md.DependencyError as exc:
        print("ERROR: faltan dependencias de Python para ejecutar la inferencia.", file=sys.stderr)
        print(f"  Detalle: {exc}", file=sys.stderr)
        print("Instala las dependencias con:", file=sys.stderr)
        print(f'  "{sys.executable}" "{md.SCRIPT_DIR / "instalar_dependencias.py"}"', file=sys.stderr)
        print("o solo las librerias (sin tocar torch):", file=sys.stderr)
        print(f'  "{sys.executable}" -m pip install -r "{md.SCRIPT_DIR / "requirements.txt"}"', file=sys.stderr)
        return 2

    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nCancelado por el usuario.", file=sys.stderr)
        return 130
    except md.DependencyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except MemoryError:
        print(f"ERROR: {md.oom_message()}", file=sys.stderr)
        return 1
    except (RuntimeError, FileNotFoundError, ValueError, OSError) as exc:
        if md.is_oom_error(exc):
            print(f"ERROR: {md.oom_message()}", file=sys.stderr)
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
