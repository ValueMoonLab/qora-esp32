/* Minimal task API for i2stest (WO4 C). */
#pragma once
#include "FreeRTOS.h"

BaseType_t xTaskCreatePinnedToCore(void (*fn)(void *), const char *name, uint32_t stack,
                                   void *arg, UBaseType_t priority, TaskHandle_t *handle, int core);
void vTaskDelay(TickType_t ticks);
