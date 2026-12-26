# Modelo principal - Entrenamiento YOLO26n

Esta carpeta contiene el cuaderno de entrenamiento del modelo principal del proyecto:

| Archivo | Descripcion |
| --- | --- |
| `entrenar_modelo_yolo26.ipynb` | Cuaderno de Google Colab para descargar el dataset desde Roboflow y hacer fine-tuning de `yolo26n.pt` con Ultralytics. |

## Requisitos

- Google Colab con GPU (el cuaderno esta preparado para una T4; en CPU funciona pero es mucho mas lento).
- Cuenta de Roboflow con un proyecto de deteccion de objetos y su **API Key**.
- Un archivo `.env` en Google Drive con la variable:

```env
ROBOFLOW_API_KEY=tu_api_key_de_roboflow
```

## Uso paso a paso

1. Sube `entrenar_modelo_yolo26.ipynb` a Google Colab y selecciona un entorno con GPU.
2. **Celda 1 - Dependencias:** instala `ultralytics`, `roboflow`, `onnx`, `esp-ppq` y librerias de apoyo.
3. **Celda 2 - Dataset:** edita las rutas y datos de tu proyecto antes de ejecutarla:
   - `dotenv_path`: ruta de tu `.env` en Google Drive.
   - `rf.workspace("...").project("...")`: workspace y proyecto de Roboflow.
   - `project.version(1)`: version del dataset que quieres descargar.
   - El formato de descarga debe ser `yolo26`.
4. **Celda 3 - `data.yaml`:** corrige automaticamente las rutas absolutas del `data.yaml` generado por Roboflow. Edita `DRIVE_SAVE_PATH` con la carpeta de Google Drive donde quieres guardar el experimento.
5. **Celda 4 - Entrenamiento:** ejecuta el fine-tuning con `YOLO('yolo26n.pt')` usando `epochs=15`, `imgsz=512`, `batch=24`, `optimizer='MuSGD'`, `lr0=0.005` y `lrf=0.01`. Ajusta `batch` si te quedas sin VRAM.

## Resultado

Al terminar, Ultralytics guarda los resultados dentro de `DRIVE_SAVE_PATH` (por defecto crea la carpeta del experimento, por ejemplo `EntrenamientoYOLO26`). El archivo que necesitas para la siguiente etapa es:

```text
DRIVE_SAVE_PATH/weights/best.pt
```

Si tu carpeta de salida es `.../EntrenamientoYOLO262`, los pesos quedan en `.../EntrenamientoYOLO262/weights/best.pt`.

## Despues del entrenamiento

`best.pt` es la entrada del cuaderno de cuantizacion (Etapa 2), que esta en la carpeta padre del repositorio:

```text
../yolo26n_esp32s3_espdl_autocuantizacion_colab.ipynb
```

Consideraciones importantes:

- El modelo debe ser **YOLO26n** con `reg_max = 1`.
- `nc` debe coincidir con el numero de clases del dataset (por ejemplo, `1` si solo detectas rostros).
- La resolucion de entrenamiento (`imgsz`) y la de cuantizacion son independientes.
- El ZIP del proyecto entrenado (`EntrenamientoYOLO262`) no se versiona en git; solo se conserva este cuaderno.

## Notas

- El texto del cuaderno conserva referencias de ejemplo (LEGO Minifigures) y salidas de una ejecucion anterior; solo debes cambiar los valores de tu proyecto en las celdas 2 y 3.
- Para ejecutar el cuaderno localmente en lugar de Colab, instala las dependencias de la celda 1 y reemplaza el montaje de Drive por rutas locales; la logica de descarga, `data.yaml` y entrenamiento es la misma.
