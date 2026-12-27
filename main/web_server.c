#include "web_server.h"
#include "mjpeg_stream.h"
#include "camera.h"
#include "led_ctrl.h"
#include "metrics.h"
#include "config_store.h"
#include "server_client.h"
#include "moondream_upload.h"
#include "cJSON.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_spiffs.h"
#include "esp_netif.h"
#include <sys/stat.h>
#include <fcntl.h>
#include <string.h>
#include "yolo_frame.h"
#include <stdlib.h>

static const char *TAG = "httpd";
static httpd_handle_t server = NULL;

/* ---------------------------------------------------------------------
 * Función auxiliar para enviar archivos desde SPIFFS
 * ------------------------------------------------------------------- */
static esp_err_t send_file(httpd_req_t *req, const char *path, const char *mime_type) {
    char filepath[64];
    snprintf(filepath, sizeof(filepath), "/spiffs%s", path);

    struct stat st;
    if (stat(filepath, &st) != 0) {
        httpd_resp_send_404(req);
        return ESP_FAIL;
    }

    FILE *f = fopen(filepath, "r");
    if (!f) return ESP_FAIL;

    char *buf = malloc(st.st_size);
    if (!buf) {
        fclose(f);
        return ESP_ERR_NO_MEM;
    }

    fread(buf, 1, st.st_size, f);
    fclose(f);

    httpd_resp_set_type(req, mime_type);
    esp_err_t res = httpd_resp_send(req, buf, st.st_size);
    free(buf);
    return res;
}

static esp_err_t threshold_get_handler(httpd_req_t *req) {
    cJSON *root = cJSON_CreateObject();
    if (!root) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    // Valores reales en uso por el firmware; el panel los carga al abrir para
    // que los sliders no muestren un valor distinto del que aplica el ESP32.
    cJSON_AddNumberToObject(root, "threshold", (double)yolo_threshold);
    cJSON_AddNumberToObject(root, "moondream_threshold", (double)moondream_threshold);

    char *str = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!str) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, str);
    cJSON_free(str);
    return ESP_OK;
}

static esp_err_t threshold_post_handler(httpd_req_t *req) {
    // BUG ARREGLADO: el buffer era char buf[5] y la guarda era
    // `if (remaining >= sizeof(buf))` -> HTTP 400. Eso rechazaba SIEMPRE: el
    // slider de index.html manda {"threshold":0.25}, o sea 16 bytes, asi que
    // yolo_threshold NUNCA llego a cambiarse desde la UI. El endpoint estaba
    // registrado y el control existir, pero era inalcanzable. 64 B sobran de
    // sobra para el cuerpo mas largo que genera el slider.
    char buf[64];
    int remaining = req->content_len;

    if (remaining <= 0 || remaining >= (int)sizeof(buf)) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Contenido JSON demasiado largo");
        return ESP_FAIL;
    }

    int received = httpd_req_recv(req, buf, remaining);
    if (received <= 0) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Error al recibir datos de red");
        return ESP_FAIL;
    }
    buf[received] = '\0';

    cJSON *root = cJSON_Parse(buf);
    if (root) {
        cJSON *thresh_json = cJSON_GetObjectItem(root, "threshold");
        if (thresh_json && cJSON_IsNumber(thresh_json)) {
            float value = (float)thresh_json->valuedouble;
            // Validar rango: el preprocesador de ESP-DL descarta por debajo de
            // 0.01 con un pre-filtrado entero, y por encima de 1.0 no hay
            // nada que detectar. Rechazar fuera de rango en vez de quemarlo
            // evita dejar el detector inservible por una currada en la UI.
            if (value >= 0.01f && value <= 1.0f) {
                // Actualizar de forma atómica la variable global utilizada en el post-procesamiento [cite: 422]
                yolo_threshold = value;
                ESP_LOGI(TAG, "🟢 Umbral de confianza YOLO actualizado dinámicamente a: %.3f", yolo_threshold);
            } else {
                ESP_LOGW(TAG, "Umbral %.3f fuera de rango [0.01, 1.0]; se ignora", value);
            }
        }
        cJSON *md_thresh_json = cJSON_GetObjectItem(root, "moondream_threshold");
        if (md_thresh_json && cJSON_IsNumber(md_thresh_json)) {
            float value = (float)md_thresh_json->valuedouble;
            if (value >= 0.01f && value <= 1.0f) {
                // Umbral de envio a Moondream2, independiente del de YOLO.
                moondream_threshold = value;
                ESP_LOGI(TAG, "🟢 Umbral de envío a Moondream2 actualizado dinámicamente a: %.3f", moondream_threshold);
            } else {
                ESP_LOGW(TAG, "Umbral Moondream2 %.3f fuera de rango [0.01, 1.0]; se ignora", value);
            }
        }
        cJSON_Delete(root);
    }

    // Responder con éxito al navegador [cite: 435]
    httpd_resp_send_chunk(req, NULL, 0);
    return ESP_OK;
}

static esp_err_t favicon_get_handler(httpd_req_t *req) {
    return send_file(req, "/favicon.ico", "image/x-icon");
}

/* ---------------------------------------------------------------------
 * GET /
 * ------------------------------------------------------------------- */
static esp_err_t index_get_handler(httpd_req_t *req) {
    return send_file(req, "/index.html", "text/html");
}

/* ---------------------------------------------------------------------
 * GET /config
 * ------------------------------------------------------------------- */
static esp_err_t config_get_handler(httpd_req_t *req) {
    return send_file(req, "/config.html", "text/html");
}

/* ---------------------------------------------------------------------
 * GET /style.css
 * ------------------------------------------------------------------- */
static esp_err_t style_get_handler(httpd_req_t *req) {
    return send_file(req, "/style.css", "text/css");
}

/* ---------------------------------------------------------------------
 * GET /script.js
 * ------------------------------------------------------------------- */
static esp_err_t script_get_handler(httpd_req_t *req) {
    return send_file(req, "/script.js", "application/javascript");
}

/* ---------------------------------------------------------------------
 * POST /api/camera
 * ------------------------------------------------------------------- */
static esp_err_t camera_api_post_handler(httpd_req_t *req) {
    char content[256] = {0};
    int received = httpd_req_recv(req, content, sizeof(content)-1);
    if (received <= 0) return ESP_FAIL;
    content[received] = 0;

    cJSON *json = cJSON_Parse(content);
    if (!json) return ESP_FAIL;

    cJSON *item = json->child;
    while (item) {
        if (cJSON_IsNumber(item)) {
            if (strcmp(item->string, "flash_intensity") == 0) {
                led_set_intensity((uint8_t)item->valueint);
            } else {
                camera_set_param(item->string, item->valueint);
            }
        }
        item = item->next;
    }

    cJSON_Delete(json);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, "{\"ok\":true}");
    return ESP_OK;
}

/* ---------------------------------------------------------------------
 * GET /api/capture
 * ------------------------------------------------------------------- */
static esp_err_t capture_get_handler(httpd_req_t *req) {
    camera_fb_t *fb = camera_capture_frame();
    if (!fb) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }

    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Content-Disposition", "attachment; filename=photo.jpg");
    esp_err_t res = httpd_resp_send(req, (char*)fb->buf, fb->len);
    camera_return_frame(fb);
    return res;
}

/* ---------------------------------------------------------------------
 * GET /api/metrics
 * ------------------------------------------------------------------- */
static esp_err_t metrics_get_handler(httpd_req_t *req) {
    cJSON *root = cJSON_CreateObject();
    if (!root) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    metrics_get_json(root);
    char *str = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    // cJSON_PrintUnformatted devuelve NULL si el buffer de heap no crece.
    // Sin este chequeo, httpd_resp_sendstr() haria strlen(NULL): mismo tipo de
    // LoadProhibited que tumbaba /api/detections.
    if (!str) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, str);
    cJSON_free(str);
    return ESP_OK;
}

/* ---------------------------------------------------------------------
 * POST /api/wifi
 * ------------------------------------------------------------------- */
/* Convierte un array JSON [b0, b1, b2, b3] en IPv4 big-endian. Devuelve 0 si
 * el array falta o tiene elementos invalidos (antes se leian sin comprobar y
 * un JSON malformado podia desreferenciar NULL y tumbar el ESP32). */
static uint32_t parse_ipv4_array(cJSON *arr) {
    if (!cJSON_IsArray(arr) || cJSON_GetArraySize(arr) != 4) return 0;
    uint32_t value = 0;
    for (int i = 0; i < 4; i++) {
        cJSON *item = cJSON_GetArrayItem(arr, i);
        if (!cJSON_IsNumber(item)) return 0;
        int octet = item->valueint;
        if (octet < 0 || octet > 255) return 0;
        value |= (uint32_t)octet << (24 - 8 * i);
    }
    return value;
}

static esp_err_t wifi_api_post_handler(httpd_req_t *req) {
    char content[256];
    int remaining = req->content_len;
    if (remaining <= 0 || remaining >= (int)sizeof(content)) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Contenido JSON invalido o demasiado largo");
        return ESP_FAIL;
    }
    int received = 0;
    while (received < remaining) {
        int r = httpd_req_recv(req, content + received, remaining - received);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
        if (r <= 0) {
            httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "No se recibio el cuerpo de la peticion");
            return ESP_FAIL;
        }
        received += r;
    }
    content[received] = 0;

    cJSON *json = cJSON_Parse(content);
    if (!json) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "JSON invalido");
        return ESP_FAIL;
    }

    cJSON *ssid_item = cJSON_GetObjectItemCaseSensitive(json, "ssid");
    cJSON *pass_item = cJSON_GetObjectItemCaseSensitive(json, "password");
    if (!cJSON_IsString(ssid_item) || !ssid_item->valuestring || ssid_item->valuestring[0] == '\0') {
        cJSON_Delete(json);
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Se requiere ssid (texto no vacio)");
        return ESP_FAIL;
    }
    const char *ssid = ssid_item->valuestring;
    const char *pass = (cJSON_IsString(pass_item) && pass_item->valuestring) ? pass_item->valuestring : "";
    bool dhcp = cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(json, "use_dhcp"));

    uint32_t ip = 0, gw = 0, nm = 0;
    if (!dhcp) {
        ip = parse_ipv4_array(cJSON_GetObjectItemCaseSensitive(json, "static_ip"));
        gw = parse_ipv4_array(cJSON_GetObjectItemCaseSensitive(json, "static_gw"));
        nm = parse_ipv4_array(cJSON_GetObjectItemCaseSensitive(json, "static_nm"));
    }

    config_store_set_wifi(ssid, pass, dhcp, ip, gw, nm);
    cJSON_Delete(json);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, "{\"ok\":true}");
    return ESP_OK;
}

/* ---------------------------------------------------------------------
 * GET /api/server
 * POST /api/server
 * Configuracion y estado del servidor externo (Moondream2).
 * ------------------------------------------------------------------- */
static esp_err_t server_send_error(httpd_req_t *req, const char *status, const char *message) {
    cJSON *root = cJSON_CreateObject();
    if (!root) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    cJSON_AddBoolToObject(root, "ok", false);
    cJSON_AddStringToObject(root, "error", message);
    char *str = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!str) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    httpd_resp_set_status(req, status);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, str);
    cJSON_free(str);
    return ESP_OK;
}

static esp_err_t server_send_state(httpd_req_t *req, bool include_ok) {
    server_config_t cfg;
    bool connected = false;
    server_client_get_state(&cfg, &connected);
    bool configured = cfg.host[0] != '\0';

    cJSON *root = cJSON_CreateObject();
    if (!root) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    if (include_ok) cJSON_AddBoolToObject(root, "ok", true);
    cJSON_AddBoolToObject(root, "configured", configured);
    cJSON_AddStringToObject(root, "host", cfg.host);
    cJSON_AddNumberToObject(root, "port", cfg.port);
    cJSON_AddBoolToObject(root, "use_tls", cfg.use_tls);
    cJSON_AddBoolToObject(root, "connected", connected);
    cJSON_AddStringToObject(root, "status",
                            !configured ? "unconfigured" : (connected ? "connected" : "disconnected"));

    char *str = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!str) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, str);
    cJSON_free(str);
    return ESP_OK;
}

static esp_err_t server_api_get_handler(httpd_req_t *req) {
    return server_send_state(req, false);
}

static esp_err_t server_api_post_handler(httpd_req_t *req) {
    char content[512];
    int remaining = req->content_len;
    if (remaining <= 0 || remaining >= (int)sizeof(content)) {
        return server_send_error(req, "400 Bad Request", "Contenido JSON invalido o demasiado largo");
    }
    int received = 0;
    while (received < remaining) {
        int r = httpd_req_recv(req, content + received, remaining - received);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
        if (r <= 0) {
            return server_send_error(req, "400 Bad Request", "No se recibio el cuerpo de la peticion");
        }
        received += r;
    }
    content[received] = '\0';

    cJSON *json = cJSON_Parse(content);
    if (!json) {
        return server_send_error(req, "400 Bad Request", "JSON invalido");
    }

    cJSON *host_item = cJSON_GetObjectItemCaseSensitive(json, "host");
    cJSON *port_item = cJSON_GetObjectItemCaseSensitive(json, "port");
    cJSON *tls_item = cJSON_GetObjectItemCaseSensitive(json, "use_tls");
    if (!cJSON_IsString(host_item) || !host_item->valuestring || !cJSON_IsNumber(port_item)) {
        cJSON_Delete(json);
        return server_send_error(req, "400 Bad Request", "Se requieren host (texto) y port (numero)");
    }
    int port = port_item->valueint;
    if (port < 1 || port > 65535 || port_item->valuedouble != (double)port) {
        cJSON_Delete(json);
        return server_send_error(req, "400 Bad Request", "El puerto debe ser un entero entre 1 y 65535");
    }
    bool use_tls = cJSON_IsTrue(tls_item);

    const char *host_arg = host_item->valuestring;
    esp_err_t err = server_client_set_config(host_arg, (uint16_t)port, use_tls);
    if (err == ESP_ERR_INVALID_ARG) {
        cJSON_Delete(json);
        return server_send_error(req, "400 Bad Request",
                                 "Host invalido: usa una IP de la LAN o un DNS (sin http://, sin puerto)");
    }
    if (err != ESP_OK) {
        cJSON_Delete(json);
        ESP_LOGE(TAG, "No se pudo guardar la configuracion del servidor externo: %s", esp_err_to_name(err));
        return server_send_error(req, "500 Internal Server Error", "No se pudo guardar la configuracion");
    }

    ESP_LOGI(TAG, "Servidor externo guardado: %s://%s:%d",
             use_tls ? "https" : "http", host_arg, port);
    cJSON_Delete(json);
    return server_send_state(req, true);
}

/* ---------------------------------------------------------------------
 * GET /api/moondream
 * Ultima respuesta `answer` del servidor externo junto con la deteccion
 * (score + bounding box) que disparo el envio. El panel la usa para
 * dibujar el texto junto a la caja correspondiente.
 * ------------------------------------------------------------------- */
static esp_err_t moondream_api_get_handler(httpd_req_t *req) {
    moondream_result_t res;
    moondream_upload_get_result(&res);

    cJSON *root = cJSON_CreateObject();
    if (!root) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    cJSON_AddBoolToObject(root, "valid", res.valid);
    if (res.valid) {
        int64_t now_ms = esp_timer_get_time() / 1000;
        int64_t age_ms = now_ms - res.timestamp_ms;
        if (age_ms < 0) age_ms = 0;
        cJSON_AddStringToObject(root, "answer", res.answer);
        cJSON_AddNumberToObject(root, "score", (double)res.score);
        cJSON_AddNumberToObject(root, "x", (double)res.x);
        cJSON_AddNumberToObject(root, "y", (double)res.y);
        cJSON_AddNumberToObject(root, "w", (double)res.w);
        cJSON_AddNumberToObject(root, "h", (double)res.h);
        cJSON_AddNumberToObject(root, "orig_width", res.orig_w);
        cJSON_AddNumberToObject(root, "orig_height", res.orig_h);
        cJSON_AddNumberToObject(root, "timestamp_ms", (double)res.timestamp_ms);
        cJSON_AddNumberToObject(root, "age_ms", (double)age_ms);
    }

    char *str = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!str) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    httpd_resp_sendstr(req, str);
    cJSON_free(str);
    return ESP_OK;
}

/* ---------------------------------------------------------------------
 * Inicio del servidor
 * ------------------------------------------------------------------- */
esp_err_t web_server_start(void) {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.max_uri_handlers = 16;
    config.stack_size = 8192;
    config.ctrl_port = 32768;

    if (httpd_start(&server, &config) != ESP_OK) {
        ESP_LOGE(TAG, "Error al iniciar el servidor HTTP");
        return ESP_FAIL;
    }

    httpd_uri_t uri = {0};

    // Rutas de archivos estáticos
    uri.uri = "/";            uri.method = HTTP_GET;  uri.handler = index_get_handler;      httpd_register_uri_handler(server, &uri);
    uri.uri = "/config";      uri.method = HTTP_GET;  uri.handler = config_get_handler;     httpd_register_uri_handler(server, &uri);
    uri.uri = "/style.css";   uri.method = HTTP_GET;  uri.handler = style_get_handler;      httpd_register_uri_handler(server, &uri);
    uri.uri = "/script.js";   uri.method = HTTP_GET;  uri.handler = script_get_handler;     httpd_register_uri_handler(server, &uri);

    // API
    uri.uri = "/api/camera";  uri.method = HTTP_POST; uri.handler = camera_api_post_handler; httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/capture"; uri.method = HTTP_GET;  uri.handler = capture_get_handler;     httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/stream";  uri.method = HTTP_GET;  uri.handler = mjpeg_stream_handler;    httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/threshold"; uri.method = HTTP_GET;  uri.handler = threshold_get_handler;  httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/threshold"; uri.method = HTTP_POST; uri.handler = threshold_post_handler; httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/metrics"; uri.method = HTTP_GET;  uri.handler = metrics_get_handler;     httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/wifi";    uri.method = HTTP_POST; uri.handler = wifi_api_post_handler;   httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/server";  uri.method = HTTP_GET;  uri.handler = server_api_get_handler;  httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/server";  uri.method = HTTP_POST; uri.handler = server_api_post_handler; httpd_register_uri_handler(server, &uri);
    uri.uri = "/api/moondream"; uri.method = HTTP_GET; uri.handler = moondream_api_get_handler; httpd_register_uri_handler(server, &uri);
    uri.uri = "/favicon.ico"; uri.method = HTTP_GET; uri.handler = favicon_get_handler;      httpd_register_uri_handler(server, &uri);

    ESP_LOGW(TAG, "Servidor HTTP iniciado en puerto 80");
    return ESP_OK;
}

/* ---------------------------------------------------------------------
 * Obtener el handle del servidor (para registrar más URIs desde main)
 * ------------------------------------------------------------------- */
httpd_handle_t web_server_get_handle(void) {
    return server;
}