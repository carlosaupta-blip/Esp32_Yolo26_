# identificacion_de_rostros

Carpeta de diagnóstico de reconocimiento facial para el proyecto de Carlos Aponte.

## Contenido

- `diagnostico_rostros.ipynb` — Cuaderno de Google Colab para probar el modelo preentrenado buffalo_l de InsightFace como segundo modelo de reconocimiento facial.

## Qué hace este cuaderno

1. Instala las dependencias (insightface, opencv-python, onnxruntime, numpy).
2. Monta Google Drive para leer las carpetas de personas y las fotos de prueba.
3. Carga el modelo buffalo_l en CPU (sin GPU).
4. Inscribe personas desde subcarpetas con el nombre de cada persona en `personas/`.
5. Prueba una foto que no está en el grupo y reporta la similitud más alta, el tiempo por imagen y posibles falsos positivos.
6. Incluye una tabla de resultados para anotar cada prueba.

## Requisitos

- Google Colab con Python 3.10 o más reciente.
- Conexión a internet (para descargar buffalo_l la primera vez, ~326 MB).
- Una carpeta de Google Drive con `identificacion_de_rostros/personas/<nombre>/` y `identificacion_de_rostros/prueba.jpg`.

## Estructura de carpetas en Drive

```
identificacion_de_rostros/
├── personas/
│   ├── Juan/
│   │   ├── foto1.jpg
│   │   └── foto2.jpg
│   └── Maria/
│       ├── foto1.jpg
│       └── foto2.jpg
└── prueba.jpg
```

## Advertencias

- Los modelos preentrenados de InsightFace son solo para investigación no comercial (consultar licencia en el repositorio oficial).
- No persistir embeddings faciales en disco sin consentimiento y plazo de borrado.
- El umbral de reconocimiento (0.4 de similitud coseno) no está calibrado; ajustar antes de usar en producción.
- No modificar el código del firmware ni otros archivos del proyecto. Solo esta carpeta nueva.