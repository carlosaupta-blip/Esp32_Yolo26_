// server_client.c
// Configuracion persistente y comprobacion de salud del servidor externo
// (Moondream2). La comprobacion usa GET /api/health por HTTP/HTTPS con
// esp_http_client, se ejecuta al arrancar/cambiar la configuracion y despues
// cada 60 s. Nunca usa ping ICMP ni envia frames (eso corresponde al Paso 2).
#include "server_client.h"
#include "config_store.h"
#include "esp_http_client.h"
#include "esp_crt_bundle.h"
#include "cJSON.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static const char *TAG = "server";

#define SERVER_HEALTH_PERIOD_MS 60000
#define SERVER_HTTP_TIMEOUT_MS  5000
#define SERVER_HEALTH_BUF_SIZE  4096
#define SERVER_DEFAULT_PORT     8000

static SemaphoreHandle_t s_lock = NULL;
static TaskHandle_t s_task = NULL;
static server_config_t s_cfg;
static bool s_connected = false;
static uint32_t s_generation = 0;
static bool s_inited = false;

typedef struct {
    char *buf;
    size_t cap;
    size_t len;
} resp_buffer_t;

static esp_err_t health_event_handler(esp_http_client_event_t *evt) {
    if (evt->event_id == HTTP_EVENT_ON_DATA && evt->data && evt->data_len > 0 && evt->user_data) {
        resp_buffer_t *rb = (resp_buffer_t *)evt->user_data;
        if (rb->buf && rb->cap > 0 && rb->len + 1 < rb->cap) {
            size_t room = rb->cap - 1 - rb->len;
            size_t copy = (size_t)evt->data_len < room ? (size_t)evt->data_len : room;
            memcpy(rb->buf + rb->len, evt->data, copy);
            rb->len += copy;
            rb->buf[rb->len] = '\0';
        }
    }
    return ESP_OK;
}

static bool host_is_valid(const char *host) {
    if (!host) return false;
    size_t len = strlen(host);
    if (len == 0 || len > SERVER_HOST_MAX_LEN) return false;
    if (host[0] == '.' || host[len - 1] == '.') return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)host[i];
        if (!(isalnum(c) || c == '.' || c == '-' || c == '_')) return false;
    }
    return true;
}

static bool health_check(const server_config_t *cfg, char *body, size_t body_cap) {
    if (!cfg || cfg->host[0] == '\0' || !body || body_cap < 2) return false;

    char url[384];
    int n = snprintf(url, sizeof(url), "%s://%s:%u/api/health",
                     cfg->use_tls ? "https" : "http", cfg->host, (unsigned)cfg->port);
    if (n < 0 || (size_t)n >= sizeof(url)) return false;

    body[0] = '\0';
    resp_buffer_t rb = { .buf = body, .cap = body_cap, .len = 0 };
    esp_http_client_config_t http_cfg = {
        .url = url,
        .method = HTTP_METHOD_GET,
        .timeout_ms = SERVER_HTTP_TIMEOUT_MS,
        .event_handler = health_event_handler,
        .user_data = &rb,
        .crt_bundle_attach = cfg->use_tls ? esp_crt_bundle_attach : NULL,
        .keep_alive_enable = false,
    };

    esp_http_client_handle_t client = esp_http_client_init(&http_cfg);
    if (!client) {
        ESP_LOGD(TAG, "No se pudo crear el cliente HTTP para %s", url);
        return false;
    }

    esp_err_t err = esp_http_client_perform(client);
    int status = (err == ESP_OK) ? esp_http_client_get_status_code(client) : -1;
    esp_http_client_cleanup(client);

    if (err != ESP_OK) {
        ESP_LOGD(TAG, "GET %s fallo: %s", url, esp_err_to_name(err));
        return false;
    }
    if (status != 200) {
        ESP_LOGD(TAG, "GET %s -> HTTP %d", url, status);
        return false;
    }

    bool connected = false;
    cJSON *root = cJSON_Parse(body);
    if (root) {
        cJSON *loaded = cJSON_GetObjectItemCaseSensitive(root, "loaded");
        cJSON *st = cJSON_GetObjectItemCaseSensitive(root, "status");
        bool has_loaded = cJSON_IsBool(loaded);
        bool has_status = cJSON_IsString(st);
        bool loaded_ok = has_loaded && cJSON_IsTrue(loaded);
        bool status_ok = has_status && strcmp(st->valuestring, "ok") == 0;
        if (has_loaded && has_status) {
            connected = loaded_ok && status_ok;
        } else if (has_loaded) {
            connected = loaded_ok;
        } else if (has_status) {
            connected = status_ok;
        }
        cJSON_Delete(root);
    } else {
        ESP_LOGD(TAG, "Respuesta de %s no es JSON valido", url);
    }
    return connected;
}

static void server_health_task(void *arg) {
    (void)arg;
    char *body = malloc(SERVER_HEALTH_BUF_SIZE);
    if (!body) {
        ESP_LOGE(TAG, "Sin memoria para el buffer de health check");
        vTaskDelete(NULL);
        return;
    }

    int last_state = -1; // 0 = no configurado, 1 = desconectado, 2 = conectado
    while (1) {
        server_config_t cfg;
        uint32_t gen;
        xSemaphoreTake(s_lock, portMAX_DELAY);
        cfg = s_cfg;
        gen = s_generation;
        xSemaphoreGive(s_lock);

        bool ok = false;
        if (cfg.host[0] != '\0') {
            ok = health_check(&cfg, body, SERVER_HEALTH_BUF_SIZE);
        }

        bool stale = false;
        xSemaphoreTake(s_lock, portMAX_DELAY);
        if (s_generation == gen) {
            s_connected = ok;
        } else {
            /* La configuracion cambio mientras se comprobaba: no publicar un
             * resultado viejo; la notificacion pendiente hara el recheck ya. */
            ok = false;
            stale = true;
        }
        xSemaphoreGive(s_lock);

        if (!stale) {
            int state = (cfg.host[0] == '\0') ? 0 : (ok ? 2 : 1);
            if (state != last_state) {
                if (state == 0) {
                    ESP_LOGI(TAG, "Servidor externo no configurado");
                } else if (state == 2) {
                    ESP_LOGI(TAG, "Servidor externo conectado: %s://%s:%u/api/health",
                             cfg.use_tls ? "https" : "http", cfg.host, (unsigned)cfg.port);
                } else {
                    ESP_LOGW(TAG, "Servidor externo desconectado: %s://%s:%u/api/health",
                             cfg.use_tls ? "https" : "http", cfg.host, (unsigned)cfg.port);
                }
                last_state = state;
            }
        }

        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(SERVER_HEALTH_PERIOD_MS));
    }
}

esp_err_t server_client_init(void) {
    if (s_inited) return ESP_OK;

    s_lock = xSemaphoreCreateMutex();
    if (!s_lock) return ESP_ERR_NO_MEM;

    memset(&s_cfg, 0, sizeof(s_cfg));
    s_cfg.port = SERVER_DEFAULT_PORT;
    if (config_store_get_server(s_cfg.host, sizeof(s_cfg.host), &s_cfg.port, &s_cfg.use_tls) != ESP_OK) {
        s_cfg.host[0] = '\0';
        if (s_cfg.port == 0) s_cfg.port = SERVER_DEFAULT_PORT;
        s_cfg.use_tls = false;
    }
    s_connected = false;
    s_generation = 0;

    if (xTaskCreate(server_health_task, "server_health", 6144, NULL, 2, &s_task) != pdPASS) {
        vSemaphoreDelete(s_lock);
        s_lock = NULL;
        return ESP_FAIL;
    }

    s_inited = true;
    ESP_LOGI(TAG, "Cliente de servidor externo iniciado (health cada 60 s)");
    return ESP_OK;
}

void server_client_get_state(server_config_t *config, bool *connected) {
    if (config) {
        memset(config, 0, sizeof(*config));
        config->port = SERVER_DEFAULT_PORT;
    }
    if (connected) *connected = false;
    if (!s_lock) return;

    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (config) *config = s_cfg;
    if (connected) *connected = s_connected;
    xSemaphoreGive(s_lock);
}

esp_err_t server_client_set_config(const char *host, uint16_t port, bool use_tls) {
    if (!s_lock) return ESP_ERR_INVALID_STATE;
    if (!host_is_valid(host)) return ESP_ERR_INVALID_ARG;
    if (port == 0) return ESP_ERR_INVALID_ARG;

    esp_err_t err = config_store_set_server(host, port, use_tls);
    if (err != ESP_OK) return err;

    xSemaphoreTake(s_lock, portMAX_DELAY);
    strlcpy(s_cfg.host, host, sizeof(s_cfg.host));
    s_cfg.port = port;
    s_cfg.use_tls = use_tls;
    s_connected = false;
    s_generation++;
    xSemaphoreGive(s_lock);

    if (s_task) xTaskNotifyGive(s_task);
    return ESP_OK;
}
