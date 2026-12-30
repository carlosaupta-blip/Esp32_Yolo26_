# Moondream2 local - modelo complementario

Inferencia local de **Moondream2 (`vikhyatk/moondream2` @ `2025-06-21`)** con el modelo base, el adaptador **LoRA PEFT** entrenado para el proyecto o el **modelo fusionado** (LoRA incorporado en pesos densos fp16, sin PEFT), en **CPU o GPU NVIDIA CUDA**, con:

- entrenamiento QLoRA en español: las respuestas humanas se usan tal cual y las pseudo-etiquetas se traducen al español con `Helsinki-NLP/opus-mt-en-es`;
- fusión del adaptador QLoRA en un modelo denso fp16 listo para inferencia directa (`moondream2_qlora_fusionado`);
- instalador que detecta GPU/CUDA y elige automáticamente `torch` CPU o CUDA (si ya hay un `torch` CUDA funcionando, lo conserva);
- detección CUDA agnóstica de versión: `auto` (por defecto) usa la GPU siempre que `torch.cuda.is_available()` sea `True` (drivers CUDA 13.x como 13.3 incluidos);
- CLI con modo de una imagen y **modo interactivo** (el modelo se carga una sola vez y se reutiliza en varias inferencias);
- **interfaz web local** (FastAPI + Uvicorn) preparada para recibir imágenes desde el **ESP32**;
- notebook de entrenamiento QLoRA para Colab y dataset de ejemplo en esta misma carpeta.

## Inicio rapido

Ejecuta estos comandos desde la carpeta `modelo_complementario/` (en Windows puedes usar `py` en lugar de `python`):

```powershell
# 1. Instalar dependencias (detecta GPU NVIDIA/CUDA y elige torch CPU o CUDA)
python instalar_dependencias.py --dry-run   # ver el plan sin instalar nada
python instalar_dependencias.py

# 2. Probar una imagen (modelo base vs adaptador LoRA)
python infer_moondream2.py --image "C:\ruta\foto.jpg"
python infer_moondream2.py --image foto.jpg --prompt "Describe la imagen." --no-compare-base

# 3. Modo interactivo: carga el modelo una sola vez y permite varias inferencias
python infer_moondream2.py --interactive

# 4. Interfaz web + API local (para el ESP32 usar --host 0.0.0.0)
python web_moondream2.py
python web_moondream2.py --host 0.0.0.0 --port 8000
# abrir en el navegador: http://127.0.0.1:8000/
```

## Contenido de la carpeta

| Archivo | Descripcion |
| --- | --- |
| `instalar_dependencias.py` | Detecta `nvidia-smi`/CUDA (vía `cuda_probe.py`) e instala `torch` CPU o CUDA + `requirements.txt`. Conserva un `torch` CUDA operativo; tiene `--dry-run`, `--cpu` y `--cuda`. |
| `cuda_probe.py` | Sondeo compartido de `nvidia-smi` (GPU, driver, versión CUDA) y elección del índice de PyTorch (`cu130`/`cu128`/`cu126`). No importa `torch`. |
| `requirements.txt` | `transformers`, `peft`, `accelerate`, `tokenizers`, `safetensors`, `huggingface-hub`, `Pillow`, `numpy`, `fastapi`, `uvicorn`, `python-multipart`. **No incluye `torch`** (lo gestiona el instalador). |
| `moondream_engine.py` | Motor compartido: descarga/carga del modelo base, detección del modelo fusionado (`moondream2_merge_info.json`), adaptador PEFT, selección de dispositivo/dtype, diagnóstico `cuda_status()`, inferencia y liberación de cache KV. |
| `infer_moondream2.py` | CLI de inferencia (una imagen o `--interactive`). |
| `web_moondream2.py` | Servidor web local FastAPI y API HTTP (`/api/health`, `/api/infer`, `/api/infer/raw`, `/api/config`). |
| `web_ui.html` | Interfaz web embebida que sirve `GET /` (sin recursos externos), con selector de dispositivo, ruta del modelo y estado CUDA. |
| `web_config.json` | **Local, no versionado** (`.gitignore`): guarda el dispositivo y la carpeta del modelo elegidos desde la web en ese equipo. |
| `colab_qlora_moondream2.ipynb` | Notebook de entrenamiento QLoRA en español y fusión a modelo denso fp16; validado en Google Colab. |
| `archivo_fine_tunning_model_complement/vlm_dataset.jsonl.txt` | Dataset de ejemplo usado por el notebook. |
| `.gitignore` | Ignora caches de Python, `web_config.json` y los artefactos locales `moondream2_qlora/`, `moondream2_qlora.zip` y `Modelos/`. |

## Requisitos

- Python 3.11+ si hay wheels de las dependencias (probado en CPU con 3.13.4 y en GPU con 3.15.3).
- ~5 GB libres en disco para descargar el modelo base si aun no esta en cache.
- Para CPU: idealmente ~6 GB de RAM libre al cargar (el modelo pesa ~3.85 GB en `bfloat16` mas caches/activaciones). En CPU funciona, pero es lento.
- Para GPU NVIDIA: ~6-8 GiB de VRAM recomendados y driver con CUDA 12.1 o superior (incluye cualquier driver CUDA 13.x, p. ej. 13.3). El instalador elige el indice CUDA mas adecuado (`cu130` para 13.x, `cu128` para 12.8+, `cu126` para 12.1–12.7).
- Conexion a Internet la primera vez (Hugging Face para el modelo base y PyPI/PyTorch para dependencias).

## Instalacion

Desde esta carpeta (`modelo_complementario/`):

```powershell
python instalar_dependencias.py --dry-run   # muestra el plan sin instalar nada
python instalar_dependencias.py             # instala segun lo detectado
```

Que hace el instalador:

1. Busca `nvidia-smi` (PATH y rutas tipicas de Windows/Linux) y obtiene GPU, VRAM, driver y version de CUDA del driver.
2. Decide `torch`:
   - **Con GPU NVIDIA y un `torch` CUDA ya operativo**: ejecuta una sonda en subproceso (`torch.cuda.is_available()`); si CUDA funciona, **conserva ese `torch` sin reinstalarlo**, sea cual sea su version exacta (por ejemplo `2.14.0+cu130`, que es la version objetivo del proyecto).
   - **Con GPU NVIDIA y `torch` CPU (o CUDA no utilizable)**: instala `torch==2.14.0+cu130|cu128|cu126` desde el indice oficial de PyTorch. Cualquier driver CUDA 13.x (13.0, 13.3, ...) usa `cu130` por compatibilidad de version menor; los 12.8+ usan `cu128` y los 12.1–12.7 `cu126`.
   - **Sin GPU NVIDIA**: si ya existe un `torch` instalado (por ejemplo `2.14.0+cpu`) **no lo toca**; si no existe, instala `torch==2.14.0+cpu`.
3. Instala `requirements.txt` (incluye FastAPI, Uvicorn y `python-multipart` para la web).
4. Verifica en un subproceso que `torch`, CUDA y todos los modulos importan correctamente; imprime el build CUDA de `torch` (`torch_cuda_build`), `cuda_device_count`, `cuda_device` y `cuda_capability` (`sm_XX`).

Opciones: `--dry-run` (no ejecuta nada), `--cpu` (fuerza plan CPU; si hay `torch` CUDA instalado lo reemplaza por CPU), `--cuda` (exige GPU NVIDIA; termina con error si no hay GPU o el driver es anterior a CUDA 12.1).

> Nota: este equipo de desarrollo no tiene GPU NVIDIA, por lo que la ruta CPU se ejecuto de extremo a extremo y la ruta CUDA se valido con pruebas unitarias de deteccion/planes de instalacion y con el chequeo de disponibilidad de wheels. En una maquina con GPU, ejecuta el instalador y revisa la verificacion final (`[OK] CUDA disponible`).

Si prefieres instalar solo las librerias Python sin tocar `torch`:

```powershell
python -m pip install -r requirements.txt
```

En Windows puede usarse `py` en lugar de `python`.

## Modelo base

- Revision fija: `vikhyatk/moondream2` @ `2025-06-21`.
- Se descarga una sola vez (solo archivos necesarios: codigo, tokenizer y `model.safetensors`; **sin los GGUF**) a:
  - Windows: `C:\Users\<usuario>\.cache\moondream2_cpu\moondream2_2025_06_21`
  - Linux: `~/.cache/moondream2_cpu/moondream2_2025_06_21`
- Si esa carpeta ya tiene el snapshot completo, no se vuelve a descargar. Puedes usar `--model-dir RUTA` para indicar otra carpeta, o cambiarla en caliente desde la interfaz web (se guarda en `web_config.json` para ese equipo; p. ej. `C:` en un equipo y `D:` en otro).
- Los pesos se cargan tensor por tensor directo al dispositivo y `dtype` final (`bfloat16` en CPU y GPU Ampere+, `float16` en GPU anteriores como T4), evitando duplicar los ~3.85 GB en RAM. En GPU se puede forzar `--dtype float16` o `--dtype bfloat16` para diagnosticar (en CPU se ignora y se usa `bfloat16`).

## Adaptador LoRA

No se versiona en git. Por defecto se busca `moondream2_qlora.zip` (o una carpeta `moondream2_qlora` que contenga `adapter_config.json` + `adapter_model.safetensors`) en:

1. esta carpeta (`modelo_complementario/`),
2. el directorio actual,
3. `~/Downloads` y `~/Descargas`.

Tambien puedes pasar `--adapter RUTA` (ZIP o carpeta). Si el ZIP contiene una unica carpeta raiz (`moondream2_qlora/`), se extrae junto al ZIP; si no, se extrae en una carpeta con el nombre del ZIP. Usa `--extract-dir` para forzar el destino. Con `--no-adapter` se usa solo el modelo base.

El adaptador debe ser LoRA PEFT con `task_type=FEATURE_EXTRACTION` (el del proyecto: `r=8`, `alpha=16`, `lora_dropout=0.05`, 96 modulos LoRA, 6,291,456 parametros en el modelo real).

### Modelo fusionado (sin PEFT)

La celda de fusion del notebook genera `Modelos/moondream2_qlora_fusionado/` con un unico `model.safetensors` fp16 (pesos base + LoRA ya sumados), `config.json`, todo el codigo remoto `*.py`, tokenizer y la marca `moondream2_merge_info.json`. Ese directorio se usa directamente en inferencia:

```powershell
python infer_moondream2.py --model-dir "RUTA\moondream2_qlora_fusionado" --no-adapter --image "foto.jpg"
python web_moondream2.py --model-dir "RUTA\moondream2_qlora_fusionado" --no-adapter
```

Al detectar la marca `moondream2_merge_info.json` (`merged: true`), `moondream_engine.py` omite automaticamente el adaptador PEFT aunque no se pase `--no-adapter` (si se pasa `--adapter` explicito junto a un modelo fusionado, falla con un mensaje claro para no aplicar dos veces el LoRA). `/api/health` expone `merged`/`merged_info` y la web etiqueta el resultado como **Modelo fusionado**. El adaptador PEFT pequeno se conserva para Colab o para cargarlo con `--adapter` sobre la base original.

## Uso por CLI

Una imagen (compara modelo base vs adaptador por defecto):

```powershell
python infer_moondream2.py --image "C:\ruta\foto.jpg"
python infer_moondream2.py --image foto.jpg --prompt "Describe la imagen." --no-compare-base
python infer_moondream2.py --image foto.jpg --adapter "C:\Descargas\moondream2_qlora.zip" --output-json resultado.json
```

Parametros utiles: `--device auto|cpu|cuda` (por defecto `auto`: usa CUDA si `torch.cuda.is_available()`), `--dtype auto|float16|bfloat16` (precision en GPU; `auto` usa `bfloat16` en `sm_80+` y `float16` en GPUs anteriores), `--debug-cuda` (registra cada etapa de `prepare_crops`/inferencia y sincroniza CUDA para localizar cierres nativos; mas lento), `--max-tokens 64`, `--temperature 0.0` (0 = greedy/determinista), `--top-p 0.3`, `--seed 42`, `--no-compare-base` (una sola pasada: solo adaptador; mas rapido), `--no-adapter`, `--model-dir`, `--extract-dir`.

Si se omite `--prompt`, se usa `"Describe la imagen."`. El JSON de salida mantiene las claves del script anterior (`timestamp`, `model`, `adapter`, `image`, `prompt`, `generation`, `results.base`, `results.adapter`, `total_seconds`, `versions`) y agrega `adapter.modules`/`adapter.parameters`.

### Modo interactivo (carga unica)

```powershell
python infer_moondream2.py --interactive
python infer_moondream2.py --interactive --image foto.jpg --no-compare-base --output-json sesion.json
```

- El modelo se carga **una sola vez** y cada inferencia lo reutiliza.
- Enter en la ruta de imagen reutiliza la ultima imagen; Enter en el prompt usa el prompt por defecto.
- `salir` (o `exit`, `quit`) termina. `Ctrl+C` durante una inferencia la cancela sin descargar el modelo; puedes seguir con otra imagen.
- Con `--output-json` se guarda/actualiza un JSON con la lista `runs` despues de cada inferencia.

## Interfaz web y API HTTP

```powershell
python web_moondream2.py                          # http://127.0.0.1:8000/
python web_moondream2.py --host 0.0.0.0 --port 8000   # accesible desde LAN / ESP32
```

El modelo se carga una vez antes de aceptar peticiones; las inferencias se serializan con un lock interno del motor. La carga, las inferencias, las recargas y el cierre se ejecutan en un unico hilo dedicado (`moondream-engine`) para no cambiar de hilo alrededor de CUDA. Opciones: `--device auto|cpu|cuda` (por defecto `auto`), `--dtype auto|float16|bfloat16` (precision en GPU), `--debug-cuda` (breadcrumbs y sincronizacion CUDA en `server_web.log`, mas lento), `--adapter`, `--no-adapter`, `--extract-dir`, `--model-dir`, `--max-upload-mb 20`, `--max-tokens-limit 512`.

Precedencia de configuracion al arrancar: argumento explicito de CLI (`--device` / `--model-dir`) > `web_config.json` (guardado desde la web) > valores por defecto (`auto` y la cache del usuario). El archivo `web_config.json` es local de cada equipo y no se versiona en git.

La interfaz en `GET /` permite arrastrar/soltar o pegar (Ctrl+V) una imagen, escribir el prompt, ajustar parametros y marcar **Comparar tambien con el modelo base** (desactivado por defecto). Al pulsar **Ejecutar inferencia** se muestra el avance real: primero la subida de la imagen (porcentaje enviado) y despues el estado confirmado por el servidor a traves de `GET /api/health` (inferencia activa, dispositivo, tiempo, pasada, caracteres generados y vista previa del texto parcial), con barra de progreso, cronometro y la pildora superior en `Infiriendo en GPU/CPU`; si hay otra inferencia en curso aparece `En cola para inferencia...`. La interfaz tambien muestra el estado del modelo, una seccion con el ejemplo de API para el ESP32 y la tarjeta **Servidor: dispositivo y modelo** con:

- **Dispositivo activo**, estado de **CUDA** (`Disponible`, `GPU detectada, CUDA no utilizable` o `No detectada`), version de PyTorch/build CUDA y GPU/driver NVIDIA detectados (con diagnostico y sugerencia si CUDA no esta disponible).
- Selector **Dispositivo** (`auto` por defecto, `cpu`, `cuda`).
- Campo **Carpeta del modelo** para indicar la ruta local (p. ej. `C:\...` en un equipo o `D:\...` en otro), con boton **Usar carpeta por defecto**.
- Boton **Aplicar y recargar modelo**: valida la ruta y el dispositivo, precarga/descarga el modelo si hace falta, cierra el motor anterior, carga el nuevo y guarda la eleccion en `web_config.json`. Si falla, intenta restaurar la configuracion anterior y muestra el error; no guarda la configuracion fallida. Durante la recarga la interfaz consulta el estado cada 1,5 s (cada 2,5 s mientras el modelo carga, cada 0,6 s durante una inferencia web en curso y cada 10 s en operacion normal) y deshabilita la inferencia.

Mientras el servidor recarga el modelo, `GET /api/health` devuelve `loaded: false` y `status: "loading"`, por lo que el ESP32 pasa a **Desconectado** y vuelve a conectar cuando termina (contrato existente del firmware).

### Endpoints

| Metodo | Ruta | Descripcion |
| --- | --- | --- |
| GET | `/` | Interfaz web. |
| GET | `/api/health` | Estado del modelo, dispositivo, adaptador, `merged`/`merged_info` (modelo fusionado), versiones, limites, bloque `cuda` (disponibilidad, build CUDA de torch, GPU, driver, `reason`/`hint`), `config` (dispositivo, carpeta, recarga) e `inference` (avance de la inferencia en curso: `active`, `pending`, `elapsed_seconds`, `device`, `pass`, `pass_index`, `total_passes`, `generated_chars`, `preview`, `completed`, `failed`, `last_duration_seconds`, `last_ok`). |
| GET | `/api/config` | Configuracion actual: `device`, `model_dir`, `default_model_dir`, `applied_device`, `reloading`, `reload_error`, `cuda`, `loaded` y `health`. |
| POST | `/api/config` | JSON `{"device": "auto|cpu|cuda", "model_dir": "RUTA"}` (ambos opcionales). Valida, recarga el modelo y persiste en `web_config.json`. Responde la configuracion actualizada con `message` o `{"ok": false, "detail": "...", "config": {...}}` y codigo `400` (dato invalido), `409` (`cuda` pedido sin CUDA utilizable o recarga ya en curso) o `500` (fallo al cargar/descargar; se intenta restaurar la configuracion anterior). |
| POST | `/api/infer` | `multipart/form-data`: `image` (archivo, obligatorio), `prompt`, `max_tokens`, `temperature`, `top_p`, `seed`, `compare_base`. Internamente usa streaming del modelo para publicar el avance en `/api/health`; la respuesta JSON no cambia. |
| POST | `/api/infer/raw` | Bytes crudos de la imagen (JPEG/PNG/WEBP/BMP/GIF) en el cuerpo; mismos parametros por query string (sin `image`). Ideal para ESP32/curl; mantiene la inferencia sin streaming y el mismo contrato JSON. |

Valores por defecto: `prompt="Describe la imagen."`, `max_tokens=64`, `temperature=0.0`, `top_p=0.3`, `seed=42`, `compare_base=false`.

Ejemplo para cambiar solo el dispositivo o la carpeta (el servidor recarga el modelo):

```bash
curl -X POST "http://127.0.0.1:8000/api/config" -H "Content-Type: application/json" \
  -d '{"device": "auto", "model_dir": "D:\\modelos\\moondream2_2025_06_21"}'
```

Ejemplos con `curl`:

```bash
# Multipart (archivo)
curl -X POST "http://127.0.0.1:8000/api/infer" \
  -F "image=@foto.jpg" \
  -F "prompt=Describe la imagen." \
  -F "max_tokens=64" \
  -F "compare_base=true"

# Bytes crudos (estilo ESP32)
curl -X POST "http://IP_DEL_PC:8000/api/infer/raw?prompt=Describe%20la%20imagen&max_tokens=64" \
  -H "Content-Type: image/jpeg" \
  --data-binary "@foto.jpg"
```

Respuesta (resumida):

```json
{
  "ok": true,
  "answer": "respuesta principal (adaptador si existe; si no, base)",
  "base_answer": null,
  "compare_base": false,
  "adapter_loaded": true,
  "merged": false,
  "base": {"answer": null, "seconds": null, "skipped": true},
  "adapter": {"answer": "...", "seconds": 1.23, "skipped": false},
  "image": {"filename": "foto.jpg", "content_type": "image/jpeg", "width": 640, "height": 480, "bytes": 51234},
  "prompt": "Describe la imagen.",
  "generation": {"max_tokens": 64, "temperature": 0.0, "top_p": 0.3, "seed": 42, "stream": false},
  "timings": {"total_seconds": 1.23, "wall_seconds": 1.24, "base_seconds": null, "adapter_seconds": 1.23},
  "model": {"id": "vikhyatk/moondream2", "revision": "2025-06-21", "device": "cpu", "dtype": "bfloat16"},
  "timestamp": "2026-01-01 12:00:00"
}
```

Si `compare_base=true` y hay adaptador, se ejecutan dos pasadas (base con `disable_adapter()` + adaptador) sin recargar el modelo; `base_answer`, `base.answer`, `timings.base_seconds` y `timings.adapter_seconds` quedan poblados. Si se inicia con `--no-adapter`, `adapter` es `null` y la respuesta principal es la del modelo base.

Codigos de error: `400` validacion/imagen invalida, `413` imagen supera `--max-upload-mb`, `422` tipo/forma incorrecta o campo obligatorio faltante (FastAPI), `503` modelo aun cargando o recargandose, `507` sin memoria (RAM/VRAM, OOM), `500` error inesperado. El detalle viene en `{"detail": "..."}` (en `/api/config` ademas se incluye `config`).

### Ejemplo ESP32 (Arduino)

Inicia el servidor con `--host 0.0.0.0` y usa la IP local de la PC. Envia los bytes JPEG directamente en el cuerpo (no hace falta multipart):

```cpp
#include <HTTPClient.h>
#include <WiFiClient.h>

// jpegBuf/jpegLen: frame JPEG capturado por la camara
String url = "http://192.168.1.50:8000/api/infer/raw"
             "?prompt=Describe%20la%20imagen&max_tokens=64";

WiFiClient client;
HTTPClient http;
http.begin(client, url);
http.addHeader("Content-Type", "image/jpeg");
int code = http.POST(jpegBuf, jpegLen);
if (code == 200) {
  String payload = http.getString();   // JSON con "answer"
  Serial.println(payload);
}
http.end();
```

Abre el puerto `8000` en el firewall de Windows si el ESP32 no conecta. El servidor procesa una inferencia a la vez; con varias imagenes seguidas pueden encolarse.

## Notas de rendimiento y GPU

- En CPU se usa `bfloat16`; la primera inferencia incluye la codificacion visual y es la mas lenta. En un equipo con poca RAM/CPU puede tardar bastante mas que en GPU.
- En CUDA: `bfloat16` para `sm_80+` (Ampere, Ada, Hopper, Blackwell) y `float16` para GPUs anteriores (por ejemplo Tesla T4 `sm_75`; `prepare_crops` se parchea para que los crops salgan en el dtype final). En `prepare_crops` el recorte, el paso a `float32` y la normalizacion se hacen en NumPy; a PyTorch solo se transfiere al final el tensor ya normalizado y contiguo, y con `--debug-cuda` se sincroniza CUDA tras la transferencia y tras cada etapa del encoder/decoder. Si se sospecha de `bfloat16` en Windows/CUDA 13, `--dtype float16` fuerza esa precision sin cambiar el resto.
- Si hay menos de ~5.5 GiB de VRAM se muestra una advertencia; si ocurre OOM se sugiere cerrar apps de GPU, reducir `max_tokens` o usar `--device cpu`. En CPU se advierte si la RAM libre es menor a ~5.2 GB.
- En cada pasada se liberan los KV cache (~0.4 GB) y se hace `gc.collect()`/`empty_cache()` al terminar; el modelo base y el adaptador quedan cargados para la siguiente inferencia.
- Para `max_tokens`, el motor valida que `imagen (730 tokens) + prompt + max_tokens` no exceda el contexto de 2048; si te pasas, reduce `max_tokens` o acorta el prompt.

## Notebook y dataset

- `colab_qlora_moondream2.ipynb` conserva la ruta de Google Colab (`/content/drive/MyDrive/...`) sin cambios. Fuera de Colab busca el dataset en la propia carpeta del notebook (`modelo_complementario/archivo_fine_tunning_model_complement/`) y guarda salidas en `modelo_complementario/Modelos/moondream2_qlora/` y `modelo_complementario/Modelos/moondream2_qlora_fusionado/`.
- `archivo_fine_tunning_model_complement/vlm_dataset.jsonl.txt` es el dataset de ejemplo (10 filas).

### Entrenamiento en español en Colab (T4) y fusión

1. Sube el notebook actualizado y el dataset a Drive y ejecuta las celdas en una T4. La celda de instalacion agrega `sentencepiece>=0.2.0` (necesaria para `MarianTokenizer`).
2. La celda del dataset usa `TARGET_LANGUAGE = "es"`. Las respuestas humanas (`answer`/`respuesta`/`target`/`caption`/`response`) se usan tal cual; las filas que solo tienen pregunta en español generan una pseudo-etiqueta con el modelo base y la traducen al español con `Helsinki-NLP/opus-mt-en-es` (MarianMT local). La caché nueva es `moondream2_pseudo_labels_cache_es.json` (`PSEUDO_CACHE_VERSION = 2`, incluye idioma y traductor); las cachés inglesas antiguas se ignoran. Si una generacion o traduccion falla, la fila se omite en lugar de entrenar con texto en ingles. Al terminar se libera el traductor de la VRAM.
3. Ejecuta entrenamiento, inferencia posterior y guardado del adaptador como antes.
4. Ejecuta la celda **10. Fusión QLoRA -> modelo denso para inferencia**: libera el modelo 4-bit, carga `vikhyatk/moondream2` @ `2025-06-21` en fp16 sin cuantizar, aplica `merge_and_unload(safe_merge=True)` y guarda `moondream2_qlora_fusionado` con `model.safetensors`, `config.json` completo, todos los `.py` del snapshot, tokenizer y `moondream2_merge_info.json`. Con `EXPORT_MERGED_ZIP = True` genera tambien el ZIP grande (desactivado por defecto). La verificacion recarga el directorio fusionado y repite las consultas de `after_predictions` (los textos pueden variar levemente respecto al adaptador 4-bit por precision numerica).
5. Descarga la carpeta `moondream2_qlora_fusionado` (o su ZIP si lo activaste) y usala en este equipo con `--model-dir RUTA --no-adapter` como se indica arriba. El ZIP pequeno `moondream2_qlora.zip` sigue disponible para cargar el adaptador PEFT sobre la base original.

En la inferencia, el adaptador actual (entrenado antes del cambio) respondia en ingles porque sus pseudo-etiquetas se generaron en ingles; hay que reentrenar en Colab con el notebook actualizado para obtener respuestas en español.

## Que se versiona en git

`.gitignore` dentro de esta carpeta excluye `__pycache__/`, `.ipynb_checkpoints/`, `web_config.json` (config local de la web por equipo), `server_web.log`, `server_crash.log` (diagnostico local), `moondream2_qlora/`, `moondream2_qlora.zip` y `Modelos/`. El modelo base (~3.85 GB) tampoco se versiona: se descarga en la cache del usuario o en la carpeta indicada con `--model-dir` / la web.

Si quieres versionar el adaptador entrenado (ZIP o carpeta) junto al codigo, comenta o borra las lineas correspondientes de `modelo_complementario/.gitignore` (ten en cuenta que el ZIP pesa decenas de MB y que conviene no subir artefactos grandes si el repositorio ya es grande). El notebook y el dataset si se versionan.

## Solucion de problemas

- **`Faltan dependencias...` / no importa `fastapi`**: ejecuta `python instalar_dependencias.py` (o `python -m pip install -r requirements.txt`).
- **`No se indico --adapter y no se encontro moondream2_qlora.zip`**: coloca el ZIP en `modelo_complementario/`, en el directorio actual o en Descargas, o pasa `--adapter RUTA`; si solo quieres el modelo base (o usas un modelo fusionado) usa `--no-adapter`.
- **`El modelo ... ya contiene el LoRA fusionado ... no se puede cargar otro adaptador encima`**: estas apuntando `--model-dir` a `moondream2_qlora_fusionado` y ademas pasaste `--adapter RUTA`. Quita `--adapter` (o usa `--no-adapter`) para usar los pesos fusionados; el LoRA ya esta incorporado.
- **El adaptador responde en ingles**: las pseudo-etiquetas del entrenamiento anterior se generaron en ingles. Reentrena en Colab con el notebook actualizado (pseudo-etiquetas traducidas al español) y usa el adaptador o el modelo fusionado nuevos; revisa en el resumen del dataset que `respuestas_humanas`/`pseudo_traducidas_nuevas` sean coherentes y que las respuestas humanas esten en español.
- **El adaptador no carga**: debe contener `adapter_config.json` y `adapter_model.safetensors`, con `peft_type=LORA` y `task_type=FEATURE_EXTRACTION`. Si el ZIP esta corrupto o tiene rutas inseguras se rechaza.
- **`Se solicito --device cuda pero torch no detecta...`**: el mensaje incluye el diagnostico (torch instalado, build CUDA de torch, driver y CUDA del driver) y el comando sugerido. Causas tipicas: `torch` CPU instalado, driver NVIDIA desactualizado o sin GPU visible. Ejecuta `python instalar_dependencias.py` (o `--cuda` para exigir GPU), reinicia la terminal y revisa `/api/health` → bloque `cuda` (`reason`, `hint`).
- **Con GPU NVIDIA no usa CUDA**: abre la web y revisa la tarjeta **Servidor: dispositivo y modelo**; con `auto` deberia mostrar `CUDA: Si · CUDA 13.0` (o el build instalado). Si dice `GPU detectada, CUDA no utilizable`, ejecuta `python instalar_dependencias.py`: si el `torch` instalado es CPU lo reemplaza por el wheel CUDA adecuado para tu driver (cualquier 13.x → `cu130`); si ya habia un `torch` CUDA funcionando, no lo toca. Luego reinicia el servidor.
- **Cambiar de equipo (ruta `C:` vs `D:`)**: en el otro equipo abre la web, escribe la carpeta del modelo en **Carpeta del modelo** (p. ej. `D:\modelos\moondream2_2025_06_21`) y pulsa **Aplicar y recargar modelo**; o pasa `--model-dir "D:\..."`. La eleccion se guarda en `web_config.json` de ese equipo; si la carpeta no existe alli se descarga.
- **El servidor no arranca por `web_config.json` con `cuda` en un equipo sin GPU**: borra `web_config.json` o inicia con `--device auto` o `--device cpu` (el argumento de CLI tiene prioridad sobre el archivo).
- **OOM de GPU/RAM**: cierra programas pesados, reduce `--max-tokens`/`max_tokens`, ejecuta con `--device cpu` o usa una GPU con ~6-8 GiB de VRAM.
- **El servidor se cierra solo al lanzar una inferencia**: ejecutalo desde una terminal (`python web_moondream2.py`) para ver el codigo de salida y revisa `server_web.log` (eventos: inicio/fin/error de cada inferencia con dispositivo y pasadas) y `server_crash.log` (volcado de `faulthandler` si hubo un crash nativo de CUDA/torch, con el hilo y la traza). Ambos archivos viven en `modelo_complementario/`, se ignoran en git y se vacian/rotan manualmente. Para localizar el punto exacto, arranca con `--debug-cuda`: el log muestra `[Diagnostico]`, `[Crops]` (modo PIL/pyvips, forma, normalizacion y transferencia), `[Etapa]` (`encode_image`, `_run_vision_encoder`, `_vis_enc`, `_vis_proj`, `_prefill`, `_decode_one_tok`) y `[CUDA] sync OK`; el hilo del motor aparece como `moondream-engine`. Aisla primero el problema con CLI en GPU:
  1. Sin adaptador ni web: `python infer_moondream2.py --device cuda --no-adapter --no-compare-base --debug-cuda --max-tokens 16 --temperature 0 --image "RUTA\foto.jpg" --prompt "Describe la imagen."`
  2. Con adaptador: el mismo comando agregando `--adapter "RUTA\moondream2_qlora.zip"`.
  3. Web en GPU sin adaptador: `python web_moondream2.py --device cuda --no-adapter --debug-cuda` e infiere desde la web.
  Si el paso 1 tambien falla, repitelo con `--dtype float16` y con un `torch` CUDA reciente (`cu128`/`cu126` si tu driver lo permite) para descartar el entorno Python/torch/CUDA. Si el CLI funciona y solo falla la web, o si los breadcrumbs muestran la ultima etapa alcanzada, adjunta `server_web.log` y `server_crash.log`.
- **La web no responde desde el ESP32**: inicia con `--host 0.0.0.0`, usa la IP local de la PC (no `127.0.0.1`), verifica que esten en la misma red y permite el puerto en el firewall.
- **Puerto ocupado**: usa `--port 8001` (u otro).
- **Imagen rechazada (400)**: debe ser JPEG/PNG/WEBP/BMP/GIF valida y no superar `--max-upload-mb`.
- **La descarga del modelo se corta**: vuelve a ejecutar; se reanuda. Si no hay espacio, libera disco o usa `--model-dir` en otra unidad.
- **GPU sin `nvidia-smi` en PATH**: `cuda_probe.py` (instalador y motor) tambien revisa `C:\Windows\System32\nvidia-smi.exe`, `Sysnative` y `C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe` (o `/usr/bin/nvidia-smi` en Linux). Actualiza el driver NVIDIA si el driver reporta CUDA anterior a 12.1.
