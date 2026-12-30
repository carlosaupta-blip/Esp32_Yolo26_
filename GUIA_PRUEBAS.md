# Guía de pruebas y depuración — ESP32-S3 YOLO26 + Moondream2

Esta guía define **cómo se prueba el firmware completo** y **cómo se investiga y
corrige un fallo** sin romper lo que ya funciona. Aplica tanto para pruebas manuales
como para el trabajo del agente en sesiones futuras.

---

## 1. Método de depuración (evidencia primero)

Ante cualquier fallo, seguir este orden y no saltar pasos:

1. **Reproducir** con el mínimo de cambios posible (mismo commit, mismos pasos).
2. **Recolectar evidencia** antes de tocar código:
   - Log serie desde el arranque (sección 3).
   - Respuesta real de los endpoints implicados (`/api/metrics`, `/api/server`,
     `/api/detections`, `/api/moondream`, `/api/capture`).
   - `git status` / `git diff` para conocer qué cambió respecto al último commit bueno.
   - Warning/error exacto de `idf.py build` y, si aplica, consola del navegador
     (F12 → Console/Network).
3. **Consultar fuentes** antes de suponer APIs o causas (sección 8):
   - Documentación oficial de ESP-IDF v6.0.2 y cuaderno de NotebookLM (copia local).
   - Headers reales en `C:\esp\v6.0.2\esp-idf\components`.
   - Contrato real de Moondream2 en `modelo_complementario/README.md` y
     `modelo_complementario/web_moondream2.py`.
4. **Corregir en un solo cambio aislado** y mínimo, respetando APIs y
   funcionalidades existentes. No reescribir áreas no relacionadas.
5. **Verificar**:
   - `idf.py build` sin errores (y `node --check main\www\script.js` si se tocó el panel).
   - `tools\smoke_test.ps1` en PASS.
   - Pruebas manuales del área afectada (sección 5).
   - `git diff` revisado: solo los archivos previstos.
6. **Documentar** en `README.md` (y en esta guía si cambia el método) y **detenerse**
   a esperar el commit del usuario antes de continuar con el siguiente paso.

Regla de seguridad: **no** activar/restaurar la cámara al arranque (ralentiza el
inicio); si algo falla, corregir la causa sin introducir esperas nuevas.

---

## 2. Checklist pre-vuelo (antes de flashear)

- [ ] `git status` muestra solo los cambios que se van a probar.
- [ ] `node --check main\www\script.js` sin errores (si el panel cambió).
- [ ] `idf.py build` termina en `Project build complete` sin errores ni warnings en
      el componente `main` (avisos internos de componentes de ESP-IDF no cuentan).
- [ ] El binario cabe en la partición de app (`Esp32_Yolo26_.bin` con margen libre).
- [ ] Si cambió `main/www/`, se regeneró `build/spiffs.bin` (lo hace `idf.py build`)
      y se va a flashear; no basta con recargar el navegador.
- [ ] Si cambió `sdkconfig`, revisar que sigan activos PSRAM, HTTPS/CA bundle y
      `LWIP_MAX_SOCKETS=10`.

---

## 3. Compilar, flashear y capturar log

Desde la raíz del repositorio (`...\Esp32_Yolo26_`) en PowerShell:

```powershell
. 'C:\Espressif\tools\Microsoft.v6.0.2.PowerShell_profile.ps1'
idf.py build
idf.py -p COM5 flash monitor        # sustituir COM5 por el puerto real
```

- Salir del monitor con `Ctrl+]`.
- Para guardar el log de una sesión en Windows (opcional):
  `Start-Transcript -Path "$env:TEMP\esp32_prueba.log"` antes de `idf.py monitor`
  y `Stop-Transcript` al terminar.
- Si la placa no arranca o no responde, capturar el log **desde el reinicio**:
  es donde aparece `Reinicio anterior: ...` (`encendido`, `BROWNOUT`, `panic`,
  `WDT`, etc.) y la causa del fallo.

---

## 4. Prueba automática de humo

`tools\smoke_test.ps1` consulta los endpoints del ESP32 (y opcionalmente el
servidor Moondream2) sin modificar la configuración del firmware:

```powershell
# Solo ESP32 (IP de la placa)
.\tools\smoke_test.ps1 -DeviceIp 192.168.1.42

# ESP32 + servidor Moondream2 en la PC y una imagen de prueba JPEG
.\tools\smoke_test.ps1 -DeviceIp 192.168.1.42 `
  -MoondreamUrl http://192.168.1.50:8000 `
  -SampleImage .\rostro.jpg

# Evitar tocar el stream o la captura si se quiere una prueba solo de API
.\tools\smoke_test.ps1 -DeviceIp 192.168.1.42 -SkipStream -SkipCapture
```

Comprueba:

| Prueba | Qué verifica |
|---|---|
| `GET /` y `GET /config` | Panel y formulario de servidor externo servidos (HTTP 200 y HTML esperado). |
| `GET /api/metrics` | JSON válido con `free_heap_kb`, `free_psram_kb`, `uptime_s`. |
| `GET /api/threshold` | Umbrales actuales en `[0.01, 1.0]` (`threshold`, `moondream_threshold`). |
| `GET /api/server` | JSON con `connected`, `status`, `configured`, `host`, `port`, `use_tls`. |
| `GET /api/detections` | JSON con `detections`, `orig_width`, `orig_height`. |
| `GET /api/moondream` | JSON con `valid`; si `valid=true`, `answer` y bounding box. |
| `GET /api/capture` | HTTP 200 y bytes iniciales JPEG (`FF D8`). |
| Puerto 81 | Conexión TCP y cabecera `HTTP/1.1 200 OK` del stream MJPEG. |
| Moondream2 `/api/health` | `loaded=true` y `status="ok"` (si se pasa `-MoondreamUrl`). |
| Moondream2 `/api/infer/raw` | `answer` no vacío (si se pasa `-SampleImage`). |

Devuelve código de salida `1` si alguna prueba falla. **No** sustituye las pruebas
visuales de sliders, canvas, limpieza del `answer`, WiFi/AP ni memoria.

---

## 5. Checklist de pruebas manuales

Marcar todas antes de dar una etapa por terminada. Las pruebas que tocan
Moondream2 requieren el servidor en la PC:

```powershell
cd modelo_complementario
python web_moondream2.py --host 0.0.0.0 --port 8000
```

(y permitir el puerto 8000 en el firewall de Windows).

### 5.1 Arranque, WiFi y NVS

- [ ] Al encender con credenciales válidas conecta y muestra IP en el HUD/`/api/metrics`.
- [ ] Sin WiFi disponible: reintenta durante **2 minutos** (intentos en 0, 30, 60 y
      90 s, con hasta 30 s de espera cada uno) y luego levanta el AP de respaldo
      `ESP32_CAM` / `123456789` en `192.168.4.1`.
- [ ] El arranque no se queda esperando la cámara de forma indefinida.
- [ ] Tras reiniciar, se conservan WiFi, configuración de cámara y servidor externo
      (NVS); los umbrales **no** se persisten (YOLO vuelve a `0.10` y Moondream2 a
      `0.50`, y el panel sincroniza los sliders al abrir con `GET /api/threshold`).
- [ ] Un `POST /api/wifi` con JSON inválido o sin `ssid` responde `400` y la placa
      sigue operativa (no se reinicia).

### 5.2 Panel y HUD

- [ ] `http://<IP>/` muestra video tras pulsar **Iniciar** y el HUD con RAM, PSRAM,
      modo WiFi, IP, uptime, estado Moondream2 y clientes.
- [ ] `http://<IP>/config` muestra los formularios de WiFi y de servidor externo.
- [ ] Los HUD se actualizan cada ~3 s sin parpadeos ni errores en consola.

### 5.3 Stream y cámara

- [ ] Botón **Iniciar/Detener** conecta y corta el stream MJPEG (puerto 81).
- [ ] **Tomar Foto** descarga un JPEG válido.
- [ ] Sliders de brillo, contraste, saturación, nitidez, etc. aplican en vivo.
- [ ] Cambiar resolución desde el panel se refleja en el video y en las cajas.

### 5.4 YOLO y umbral de visualización

- [ ] Con el stream activo y un rostro visible aparecen cajas verdes con
      `Rostro: NN%` y en el log `Inferencia OK ...` con tiempos.
- [ ] Al mover el slider **Umbral YOLO** (`POST /api/threshold` con
      `{"threshold": ...}`), aparecen/desaparecen cajas y el log muestra
      `Umbral de confianza YOLO actualizado dinámicamente`.
- [ ] Al tapar el rostro o detener el stream, las cajas desaparecen.
- [ ] Al abrir el panel, los sliders muestran los valores reales del firmware
      (`GET /api/threshold`, p. ej. YOLO en `0.10`), no un valor fijo del HTML.

### 5.5 Servidor externo (configuración y health check)

- [ ] En `/config`, guardar `host = IP_DE_LA_PC` (o DNS), `port = 8000`, HTTPS
      desmarcado (HTTP local). Guardar no reinicia la placa.
- [ ] En el log: `Servidor externo guardado: http://...` y comprobación inmediata de
      `/api/health`.
- [ ] En el HUD: `Moondream2: Conectado` en verde cuando el modelo está cargado;
      `Desconectado` en gris si no está configurado, si el servidor no responde o
      si `/api/health` devuelve `loaded:false` / `status:"loading"`.
- [ ] Apagar el servidor de la PC: en ≤ 60 s el HUD pasa a `Desconectado`.
- [ ] Volver a encender el servidor: en ≤ 60 s vuelve a `Conectado`.
- [ ] Guardar la configuración, reiniciar la placa y verificar que persiste y
      reconecta sola.
- [ ] En la web de Moondream2 (`http://IP_PC:8000/`), la tarjeta **Servidor: dispositivo
      y modelo** muestra el dispositivo activo y el estado de CUDA; con GPU NVIDIA y el
      instalador ejecutado debe indicar `CUDA: Si` y dispositivo activo `GPU ...` con
      `auto` (por ejemplo con driver CUDA 13.3).
- [ ] Cambiar **Carpeta del modelo** a otra ruta (p. ej. `D:\...`) o cambiar el
      dispositivo y pulsar **Aplicar y recargar modelo**: el modelo recarga, la web
      muestra el mensaje de éxito y `web_config.json` guarda la elección; al reiniciar
      el servidor se respeta esa ruta/dispositivo.
- [ ] Mientras recarga, `/api/health` devuelve `loaded:false`/`status:"loading"` y el
      HUD pasa a `Desconectado`; al terminar vuelve a `Conectado` en ≤ 60 s.
- [ ] En la web de Moondream2, al pulsar **Ejecutar inferencia** aparece la barra de
      progreso con el porcentaje de subida y luego `Confirmado por el servidor: inferencia
      activa` con tiempo, dispositivo (`GPU ...` o `CPU`), pasada y texto parcial; la
      píldora superior muestra `Infiriendo en GPU/CPU`. En ese momento
      `curl http://IP_PC:8000/api/health` incluye `inference.active: true`; al terminar
      pasa a `active: false` con `completed` incrementado y la respuesta normal.
- [ ] Modelo fusionado (tras reentrenar y ejecutar la celda de fusión en Colab): arrancar
      `python web_moondream2.py --model-dir "RUTA\moondream2_qlora_fusionado" --no-adapter`
      (o sin `--no-adapter` si no se pasa `--adapter`); `GET /api/health` debe mostrar
      `merged: true`, `adapter_loaded: false` y `status: "ok"`, la web debe indicar
      **Modelo fusionado** y la inferencia debe responder en español. Si se pasa `--adapter`
      junto al modelo fusionado, el arranque debe fallar con un mensaje claro.
- [ ] Adaptador PEFT reentrenado en español: arrancar con `--adapter` sobre la base original;
      `/api/health` muestra `adapter_loaded: true`, `merged: false` y las respuestas deben
      estar en español (las del adaptador anterior en inglés eran esperadas por sus
      pseudo-etiquetas inglesas).
- [ ] Estabilidad de inferencia en GPU (sin cierres silenciosos):
  - [ ] CLI aislado sin web ni adaptador:
        `python infer_moondream2.py --device cuda --no-adapter --no-compare-base --debug-cuda --max-tokens 16 --temperature 0 --image "RUTA\foto.jpg" --prompt "Describe la imagen."`
        Termina con respuesta y código 0; en consola aparecen `[Crops]` (recorte PIL/pyvips,
        normalización NumPy y transferencia), `[Etapa]` (`encode_image`, `_run_vision_encoder`,
        `_vis_enc`, `_vis_proj`, `_prefill`, `_decode_one_tok`) y `[CUDA] sync OK`.
  - [ ] CLI con adaptador (`--adapter "RUTA\moondream2_qlora.zip"`) también termina sin crash.
  - [ ] Web en GPU: `python web_moondream2.py --device cuda --no-adapter --debug-cuda`;
        una inferencia desde la web responde y `server_web.log` muestra la secuencia completa
        (`[Diagnostico]`, `[Crops]`, `[Etapa]`, `[Inferencia] inicio` y `fin ok=True`), sin un
        nuevo volcado en `server_crash.log`; el hilo del motor figura como `moondream-engine`
        en `faulthandler`.
  - [ ] Si falla, repetir el CLI y la web con `--dtype float16`; adjuntar `server_web.log` y
        `server_crash.log` con la última etapa registrada para identificar si el fallo es de
        entorno CUDA/torch, de PEFT o del hilo del servidor.
- [ ] Opcional HTTPS: marcar TLS con un servidor con certificado válido; debe
      conectar usando el CA bundle compilado.

### 5.6 Envío a Moondream2 y `answer` en el canvas

- [ ] Con el servidor conectado y una detección cuyo score sea `>=` al slider
      **Umbral Moondream2 (envío)** (independiente del de YOLO), en el log aparece
      `Frame ... encolado para Moondream2` y luego
      `Moondream2 [score ..., N ms]: <answer>`.
- [ ] Como máximo se encola **un envío por inferencia** (el de la mejor detección).
- [ ] Si se sube el umbral de envío por encima del score del rostro, ya no se encola
      nada, aunque la caja siga dibujada (si supera el umbral YOLO).
- [ ] Si se baja el umbral de envío por debajo del de YOLO, YOLO infiere con el menor
      pero sigue dibujando solo las cajas `>= yolo_threshold`.
- [ ] En el panel, el texto `answer` aparece en un recuadro oscuro con borde verde
      junto a la caja que disparó el envío, con ajuste de línea.
- [ ] `GET /api/moondream` devuelve `valid=true`, `answer`, `score`, bbox
      (`x,y,w,h`), `orig_width`, `orig_height`, `timestamp_ms` y `age_ms`.
- [ ] **Limpieza:**
  - [ ] Al tapar el rostro o retirarlo de la pantalla, el texto desaparece en el
        siguiente sondeo (≤ 1 s).
  - [ ] Al detener el stream, canvas y texto se limpian.
  - [ ] Si el rostro se mueve y YOLO sigue detectándolo, el texto se mantiene
        mientras el IoU con la nueva caja sea `>= 0.2` y la resolución coincida.
- [ ] **Servidor caído / sin conexión:**
  - [ ] Con el servidor desconectado no se encola nada, no hay fugas de memoria y
        el `answer` anterior deja de mostrarse si ya no hay detección que coincida.
  - [ ] Con el servidor caído a mitad de un envío, hay log de error/timeout y el
        frame se libera; no se reinicia la placa.
- [ ] **Respuestas anómalas:** servidor que devuelve JSON sin `answer` o no-JSON
      deja log de advertencia y no rompe el panel; error HTTP 4xx/5xx registra
      `detail` si existe.
- [ ] Cola llena (2 eventos): se registra `Cola de Moondream2 llena; frame
      descartado` y el frame se libera.

### 5.7 Memoria, cola y estabilidad

- [ ] Con el stream activo, observar `RAM libre` / `PSRAM libre` en el HUD o
      `/api/metrics` durante varios minutos con y sin servidor conectado: no debe
      haber una caída sostenida (oscilaciones pequeñas normales).
- [ ] Con el servidor **desconectado** y detecciones activas, el ESP32 sigue
      estable y no se reinicia (los frames no se encolan y `main.c` libera
      `frame.buf`; la tarea de subida libera cualquier JPEG que reciba sin conexión).
- [ ] Consumos fijos esperados: buffer de respuesta de 8 KB en PSRAM, stack de
      tarea de 8 KB y cola de profundidad 2. No crecen con el tiempo. Si falla la
      reserva de esos 8 KB, la tarea sigue drenando y liberando la cola (reintenta
      reservar el buffer en cada evento).
- [ ] Capturar el log serie durante la prueba: no deben aparecer `Reinicio anterior:
      panic/WDT/BROWNOUT` ni errores de `malloc`/`LoadProhibited`.

### 5.8 Regresión general

- [ ] Múltiples rostros: se dibujan todas las cajas sobre el umbral YOLO.
- [ ] El JSON de `/api/detections` siempre es válido (aunque haya 10 detecciones).
- [ ] El stream no se corta al guardar servidor, mover umbrales o subir frames.
- [ ] El log de tiempos mantiene el formato `Tiempos | JPEG | Pre | Inf | Post | Total`.

---

## 6. Depuración por síntoma

| Síntoma | Dónde mirar primero | Causa probable / acción |
|---|---|---|
| Error de compilación o API desconocida | Salida de `idf.py build`, header real en `C:\esp\v6.0.2\esp-idf\components`, docs oficiales | API no soportada en v6.0.2 o include faltante. Consultar NotebookLM/copia local antes de cambiar código. |
| La placa se reinicia sola | Log desde el arranque (`Reinicio anterior: ...`), `/api/metrics`, HUD | `BROWNOUT` → alimentación/cable; `panic`/`LoadProhibited` → puntero/buffer; `WDT` → bloqueo en tarea; revisar diff reciente y memoria. |
| El panel no carga | IP, `/api/metrics`, modo WiFi en log/HUD | IP distinta, AP de respaldo, poca señal, o `web_server` no arrancó. |
| No hay stream en puerto 81 | Log `stream_srv`, firewall, otra app usando el puerto | Cliente no conectado, error de cámara o red. |
| No aparecen cajas YOLO | Log de inferencia, slider umbral, HUD clientes, `/api/detections` | **Sin cliente de stream activo `main.c` no procesa frames**; umbral demasiado alto; el modelo tarda varios segundos por inferencia. |
| `/api/detections` devuelve error 500 | Log `main`, tamaño del JSON en pila | Más de 10 detecciones o buffer insuficiente; no volver a cJSON en ese handler (histórico de fallo por heap). |
| El slider de umbral no tiene efecto | Pestaña Network (F12), log `Umbral ... actualizado` | Body inválido, valor fuera de `[0.01, 1.0]`, o no se reflasheó el SPIFFS (`index.html`/`script.js`). |
| HUD `Moondream2: Desconectado` con servidor encendido | `curl http://IP_PC:8000/api/health`, `/api/server`, firewall, log `server_client.c` | Servidor con `--host 127.0.0.1` en vez de `0.0.0.0`, puerto/host mal, firewall, modelo aún cargando (`loaded:false`), TLS marcado con servidor HTTP o viceversa. |
| No se encola ningún frame | Log `main`, score de la detección, `/api/server` | Score menor que `moondream_threshold`, servidor no conectado, o sin detecciones sobre el umbral. |
| Se encola pero nunca llega `answer` | Log `moondream` (errores HTTP/JSON), log del servidor PC, `POST /api/infer/raw` con `curl`/smoke test | Timeout (60 s), servidor ocupado/caído, JPEG inválido, respuesta sin `answer`. |
| El `answer` no se dibuja | `/api/moondream`, consola del navegador, Network | `valid=false`, bbox que no coincide (`IoU < 0.2` o cambió `orig_width/height`), error JS o `script.js` viejo en SPIFFS. |
| El `answer` no desaparece | `/api/detections` (¿sigue la detección?), `/api/moondream`, consola | Si la caja sigue presente el texto se mantiene a propósito; si no hay detección y persiste, revisar que se haya flasheado el `script.js` nuevo y que el canvas se esté redibujando. |
| Memoria baja o reinicio sin conexión al servidor | `/api/metrics`, log, `moondream_upload.c` y `main.c` | Verificar que `frame.buf` siempre se libere; cola de 2; el buffer de respuesta se reserva una vez (8 KB fijos). |
| `GET /api/capture` falla | Log de cámara, stream activo | Cámara ocupada por el stream; reintentar o revisar driver. |

---

## 7. Evidencia mínima para investigar un fallo

Adjuntar siempre que se reporte o investigue algo:

1. Commit exacto (`git log --oneline -1`) y `git status`.
2. Salida de `idf.py build` desde la línea de error/warning (o `Project build complete`).
3. Log serie desde el arranque hasta el fallo (recortado a lo relevante).
4. Respuesta cruda de los endpoints implicados (p. ej. `curl http://IP/api/moondream`).
5. Pasos reproducibles y frecuencia (siempre / intermitente).
6. Si es del panel: captura o texto de la consola del navegador (F12) y, si aplica,
   screenshot del canvas.

---

## 8. Fuentes obligatorias antes de tocar código

- **ESP-IDF v6.0.2**: `C:\esp\v6.0.2\esp-idf\components\...` (headers y
  implementación reales) y documentación oficial.
- **Cuaderno de NotebookLM (copia local fuera del repo)**:
  `C:\Users\Admin\Documents\UPTA\Tesis Maestria\NotebookLM_Copia_ESP-IDF_v6_Getting_Started_614e4450.md`
  (útil para dudas de ESP-IDF; incluirlo en la investigación cuando surja un error).
- **Servidor Moondream2**: `modelo_complementario/README.md`,
  `modelo_complementario/web_moondream2.py` y `modelo_complementario/moondream_engine.py`
  (contrato real de `/api/health` y `/api/infer/raw`, errores y tiempos).
- **README principal**: secciones 7.5, 8 y 10 del `README.md`.

No suponer APIs ni formatos: si no está en una fuente oficial o en el código real,
verificarlo primero.

---

## 9. Criterio de "terminado" para cada cambio

Un cambio solo está terminado cuando:

- [ ] `idf.py build` compila sin errores (y sin warnings nuevos).
- [ ] `node --check main\www\script.js` pasa si se tocó el panel.
- [ ] `tools\smoke_test.ps1` devuelve PASS en el ESP32 (si hay placa disponible).
- [ ] Las pruebas manuales del área afectada pasan.
- [ ] No se añadieron esperas/restauraciones que ralenticen el arranque.
- [ ] `README.md` (y esta guía si cambia el método) está actualizado.
- [ ] `git diff` contiene solo los archivos previstos.
- [ ] Se avisa al usuario y se espera su commit antes del siguiente paso.
