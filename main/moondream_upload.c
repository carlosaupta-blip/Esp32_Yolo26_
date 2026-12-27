// moondream_upload.c
// Sube el frame JPEG que disparo una deteccion a POST /api/infer/raw del
// servidor externo Moondream2 y guarda el campo `answer` de la respuesta.
// La tarea corre en prioridad baja para no competir con el stream ni con YOLO.
#include "moondream_upload.h"
#include "server_client.h"
#include "esp_http_client.h"
#include "esp_crt_bundle.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "cJSON.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *TAG = "moondream";

/* Los valores por defecto de /api/infer/raw (max_tokens=64, temperature=0,
 * top_p=0.3, seed=42, compare_base=false) se dejan tal cual; solo se fija el
 * prompt en la query string, codificado para URL. */
#define MOONDREAM_PROMPT_QUERY "prompt=describe%20la%20imagen%20en%20pocas%20palabras"

#define MOONDREAM_QUEUE_DEPTH      2
#define MOONDREAM_TASK_STACK       8192
#define MOONDREAM_TASK_PRIO        2
#define MOONDREAM_TASK_CORE        0
/* En CPU la inferencia de Moondream2 puede tardar bastante mas que en GPU;
 * timeout_ms de esp_http_client cubre la espera de cabeceras de respuesta. */
#define MOONDREAM_HTTP_TIMEOUT_MS  60000
#define MOONDREAM_RESP_BUF_SIZE    8192
#define MOONDREAM_URL_MAX_LEN      448

float moondream_threshold = 0.50f;

static QueueHandle_t s_queue = NULL;
static TaskHandle_t s_task = NULL;
static SemaphoreHandle_t s_result_lock = NULL;
static moondream_result_t s_result;
static bool s_inited = false;

typedef struct {
    char *buf;
    size_t cap;
    size_t len;
    bool overflow;
} response_buffer_t;

static esp_err_t upload_event_handler(esp_http_client_event_t *evt) {
    if (evt->event_id == HTTP_EVENT_ON_DATA && evt->data && evt->data_len > 0 && evt->user_data) {
        response_buffer_t *rb = (response_buffer_t *)evt->user_data;
        if (!rb->buf || rb->cap < 2) return ESP_OK;
        size_t room = rb->cap - 1 - rb->len;
        size_t copy = (size_t)evt->data_len < room ? (size_t)evt->data_len : room;
        if (copy > 0) {
            memcpy(rb->buf + rb->len, evt->data, copy);
            rb->len += copy;
            rb->buf[rb->len] = '\0';
        }
        if (copy < (size_t)evt->data_len) rb->overflow = true;
    }
    return ESP_OK;
}

static void log_http_error(int status, const response_buffer_t *rb) {
    cJSON *root = (rb->buf && rb->len > 0) ? cJSON_Parse(rb->buf) : NULL;
    if (root) {
        cJSON *detail = cJSON_GetObjectItemCaseSensitive(root, "detail");
        if (cJSON_IsString(detail) && detail->valuestring) {
            ESP_LOGW(TAG, "Moondream2 HTTP %d: %s", status, detail->valuestring);
        } else {
            ESP_LOGW(TAG, "Moondream2 HTTP %d: %.200s", status, rb->buf);
        }
        cJSON_Delete(root);
    } else if (rb->buf && rb->len > 0) {
        ESP_LOGW(TAG, "Moondream2 HTTP %d: %.200s", status, rb->buf);
    } else {
        ESP_LOGW(TAG, "Moondream2 HTTP %d sin cuerpo de respuesta", status);
    }
}

/* Devuelve true solo si el POST termino en HTTP 200 (el cuerpo queda en rb). */
static bool upload_frame(const server_config_t *cfg, const moondream_event_t *ev, response_buffer_t *rb) {
    char url[MOONDREAM_URL_MAX_LEN];
    int n = snprintf(url, sizeof(url), "%s://%s:%u/api/infer/raw?%s",
                     cfg->use_tls ? "https" : "http", cfg->host, (unsigned)cfg->port,
                     MOONDREAM_PROMPT_QUERY);
    if (n < 0 || (size_t)n >= sizeof(url)) {
        ESP_LOGE(TAG, "URL de inferencia de Moondream2 demasiado larga");
        return false;
    }
    if (!ev->jpeg || ev->jpeg_len == 0 || ev->jpeg_len > (size_t)INT_MAX) return false;

    rb->len = 0;
    rb->overflow = false;
    if (rb->buf && rb->cap > 0) rb->buf[0] = '\0';

    esp_http_client_config_t http_cfg = {
        .url = url,
        .method = HTTP_METHOD_POST,
        .timeout_ms = MOONDREAM_HTTP_TIMEOUT_MS,
        .event_handler = upload_event_handler,
        .user_data = rb,
        .crt_bundle_attach = cfg->use_tls ? esp_crt_bundle_attach : NULL,
        .keep_alive_enable = false,
    };

    esp_http_client_handle_t client = esp_http_client_init(&http_cfg);
    if (!client) {
        ESP_LOGW(TAG, "No se pudo crear el cliente HTTP para %s", url);
        return false;
    }

    /* set_post_field no copia el buffer: ev->jpeg debe seguir vivo hasta que
     * termine esp_http_client_perform(); la tarea lo libera despues. */
    esp_err_t err = esp_http_client_set_header(client, "Content-Type", "image/jpeg");
    if (err == ESP_OK) {
        err = esp_http_client_set_post_field(client, (const char *)ev->jpeg, (int)ev->jpeg_len);
    }
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "No se pudo preparar el POST a %s: %s", url, esp_err_to_name(err));
        esp_http_client_cleanup(client);
        return false;
    }

    err = esp_http_client_perform(client);
    int status = (err == ESP_OK) ? esp_http_client_get_status_code(client) : -1;
    esp_http_client_cleanup(client);

    if (err != ESP_OK) {
        ESP_LOGW(TAG, "POST %s fallo: %s", url, esp_err_to_name(err));
        return false;
    }
    if (status != 200) {
        log_http_error(status, rb);
        return false;
    }
    return true;
}

static void store_answer(const moondream_event_t *ev, const char *answer) {
    if (!s_result_lock) return;
    if (xSemaphoreTake(s_result_lock, portMAX_DELAY) != pdTRUE) return;
    memset(&s_result, 0, sizeof(s_result));
    s_result.valid = true;
    strlcpy(s_result.answer, answer, sizeof(s_result.answer));
    s_result.score = ev->score;
    s_result.x = ev->x;
    s_result.y = ev->y;
    s_result.w = ev->w;
    s_result.h = ev->h;
    s_result.orig_w = ev->orig_w;
    s_result.orig_h = ev->orig_h;
    s_result.timestamp_ms = esp_timer_get_time() / 1000;
    xSemaphoreGive(s_result_lock);
}

static void moondream_upload_task(void *arg) {
    (void)arg;

    response_buffer_t rb = {
        .buf = heap_caps_malloc(MOONDREAM_RESP_BUF_SIZE, MALLOC_CAP_SPIRAM),
        .cap = MOONDREAM_RESP_BUF_SIZE,
        .len = 0,
        .overflow = false,
    };
    if (!rb.buf) rb.buf = malloc(MOONDREAM_RESP_BUF_SIZE);
    if (!rb.buf) {
        // No se elimina la tarea: sigue drenando la cola y liberando los frames
        // si no hay memoria para la respuesta, y reintenta reservar el buffer en
        // cada evento para no dejar la cola sin consumidor.
        ESP_LOGE(TAG, "Sin memoria para el buffer de respuesta de Moondream2; se reintentara y se descartaran frames");
    }

    ESP_LOGI(TAG, "Tarea de subida a Moondream2 lista (umbral %.2f)", moondream_threshold);

    moondream_event_t ev;
    while (1) {
        if (xQueueReceive(s_queue, &ev, portMAX_DELAY) != pdTRUE) continue;

        if (!rb.buf) {
            rb.buf = heap_caps_malloc(MOONDREAM_RESP_BUF_SIZE, MALLOC_CAP_SPIRAM);
            if (!rb.buf) rb.buf = malloc(MOONDREAM_RESP_BUF_SIZE);
            if (rb.buf) {
                rb.len = 0;
                rb.overflow = false;
                ESP_LOGI(TAG, "Buffer de respuesta de Moondream2 reservado tras reintento");
            }
        }
        if (!rb.buf) {
            // Sin buffer de respuesta no se puede subir; se libera el JPEG para
            // no retener la cola ni agotar la memoria.
            free(ev.jpeg);
            continue;
        }

        server_config_t cfg;
        bool connected = false;
        server_client_get_state(&cfg, &connected);
        if (!connected || cfg.host[0] == '\0') {
            ESP_LOGD(TAG, "Servidor externo no conectado; frame descartado");
            free(ev.jpeg);
            continue;
        }

        int64_t t0 = esp_timer_get_time();
        bool ok = upload_frame(&cfg, &ev, &rb);
        int64_t elapsed_ms = (esp_timer_get_time() - t0) / 1000;
        if (ok) {
            cJSON *root = rb.buf ? cJSON_Parse(rb.buf) : NULL;
            if (!root) {
                ESP_LOGW(TAG, "Respuesta de Moondream2 no es JSON valido (%u bytes%s)",
                         (unsigned)rb.len, rb.overflow ? ", truncada" : "");
            } else {
                cJSON *answer = cJSON_GetObjectItemCaseSensitive(root, "answer");
                if (cJSON_IsString(answer) && answer->valuestring) {
                    ESP_LOGI(TAG, "Moondream2 [score %.2f, %" PRId64 " ms]: %s",
                             ev.score, elapsed_ms, answer->valuestring);
                    store_answer(&ev, answer->valuestring);
                } else {
                    ESP_LOGW(TAG, "Respuesta de Moondream2 sin campo answer");
                }
                cJSON_Delete(root);
            }
        } else {
            ESP_LOGD(TAG, "Sin respuesta valida de Moondream2 tras %" PRId64 " ms", elapsed_ms);
        }

        free(ev.jpeg);
    }
}

esp_err_t moondream_upload_init(void) {
    if (s_inited) return ESP_OK;

    s_result_lock = xSemaphoreCreateMutex();
    if (!s_result_lock) return ESP_ERR_NO_MEM;

    s_queue = xQueueCreate(MOONDREAM_QUEUE_DEPTH, sizeof(moondream_event_t));
    if (!s_queue) {
        vSemaphoreDelete(s_result_lock);
        s_result_lock = NULL;
        return ESP_ERR_NO_MEM;
    }

    memset(&s_result, 0, sizeof(s_result));
    if (xTaskCreatePinnedToCore(moondream_upload_task, "moondream_up", MOONDREAM_TASK_STACK,
                                NULL, MOONDREAM_TASK_PRIO, &s_task, MOONDREAM_TASK_CORE) != pdPASS) {
        vQueueDelete(s_queue);
        s_queue = NULL;
        vSemaphoreDelete(s_result_lock);
        s_result_lock = NULL;
        return ESP_FAIL;
    }

    s_inited = true;
    return ESP_OK;
}

bool moondream_upload_enqueue(moondream_event_t *event) {
    if (!event || !event->jpeg || event->jpeg_len == 0) return false;
    if (!s_queue) return false;
    if (xQueueSend(s_queue, event, 0) != pdTRUE) return false;
    event->jpeg = NULL; // la cola es ahora la duena del buffer
    return true;
}

void moondream_upload_get_result(moondream_result_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!s_result_lock) return;
    if (xSemaphoreTake(s_result_lock, pdMS_TO_TICKS(100)) != pdTRUE) return;
    *out = s_result;
    xSemaphoreGive(s_result_lock);
}
