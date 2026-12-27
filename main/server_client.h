// server_client.h
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"

/* Longitud maxima de un hostname DNS (sin contar el '\0'). */
#define SERVER_HOST_MAX_LEN 253

typedef struct {
    char host[SERVER_HOST_MAX_LEN + 1];
    uint16_t port;
    bool use_tls;
} server_config_t;

/* Carga la configuracion de NVS y arranca la tarea de health check (/api/health cada 60 s). */
esp_err_t server_client_init(void);

/* Copia atomica de la configuracion actual y del estado de conexion. */
void server_client_get_state(server_config_t *config, bool *connected);

/* Valida, persiste en NVS y aplica una nueva configuracion. Dispara una comprobacion inmediata. */
esp_err_t server_client_set_config(const char *host, uint16_t port, bool use_tls);
