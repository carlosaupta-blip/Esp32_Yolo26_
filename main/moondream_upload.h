// moondream_upload.h
// Envio del frame JPEG que disparo una deteccion al servidor externo
// Moondream2 (POST /api/infer/raw) y estado de la ultima respuesta `answer`.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

/* Longitud maxima del texto `answer` que se conserva para dibujarlo en el HUD
 * (se trunca si el servidor devuelve algo mas largo). */
#define MOONDREAM_ANSWER_MAX 512

/* Datos de la deteccion que disparo el envio del frame. Las coordenadas estan
 * en pixeles de la imagen original de captura (orig_w x orig_h), igual que las
 * que publica /api/detections. */
typedef struct {
    uint8_t *jpeg;      // buffer del JPEG (la cola toma posesion si se acepta)
    size_t jpeg_len;
    float score;
    float x;
    float y;
    float w;
    float h;
    int orig_w;
    int orig_h;
} moondream_event_t;

/* Ultima respuesta valida del servidor externo (para dibujarla en el panel). */
typedef struct {
    bool valid;
    char answer[MOONDREAM_ANSWER_MAX];
    float score;
    float x;
    float y;
    float w;
    float h;
    int orig_w;
    int orig_h;
    int64_t timestamp_ms; // uptime en ms cuando llego la respuesta
} moondream_result_t;

/* Umbral de envio a Moondream2 (score minimo de la mejor deteccion). Es
 * independiente de yolo_threshold, que solo controla el dibujo de las cajas. */
extern float moondream_threshold;

/* Inicializa la cola y la tarea de subida (prioridad baja). */
esp_err_t moondream_upload_init(void);

/* Encola un frame para enviarlo a POST /api/infer/raw. No bloquea.
 * Devuelve true si la cola tomo posesion de event->jpeg; si devuelve false el
 * llamador sigue siendo dueno del buffer y debe liberarlo. */
bool moondream_upload_enqueue(moondream_event_t *event);

/* Copia la ultima respuesta valida (si existe). */
void moondream_upload_get_result(moondream_result_t *out);
