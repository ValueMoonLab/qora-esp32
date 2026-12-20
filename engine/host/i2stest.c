/* Error-path test for firmware/drivers/i2s_player.c (WO4 C).

   i2s_player.c reaches the outside world through four stubbed headers under
   engine/host/stubs/, so i2s_player_start() can be driven through each failure path
   without an ESP32.  Every branch must undo exactly the resources it acquired.

     i2stest

   The player task is never scheduled: xTaskCreatePinnedToCore only records the call,
   so the queue and handle invariants can be checked from the caller side. */
#include "i2s_player.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/i2s_std.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

/* tv_kernels.h (pulled in by i2s_player.c) declares these; this test is the allocator. */
void *tv_alloc(size_t n) { return malloc(n); }
void tv_free(void *p) { free(p); }

struct i2s_stub_channel { int marker; };
static struct i2s_stub_channel chan;
static struct { int marker; } queue_obj;

static int fail_init, fail_enable, fail_queue, fail_task;
static int n_new, n_del, n_enable, n_disable, n_qcreate, n_qdel, n_task;
static i2s_chan_handle_t last_del, last_disable;
static QueueHandle_t last_qdel;

static void reset_counters(void) {
    fail_init = fail_enable = fail_queue = fail_task = 0;
    n_new = n_del = n_enable = n_disable = n_qcreate = n_qdel = n_task = 0;
    last_del = last_disable = NULL;
    last_qdel = NULL;
}

esp_err_t i2s_new_channel(const i2s_chan_config_t *config, i2s_chan_handle_t *tx, i2s_chan_handle_t *rx) {
    (void)config;
    n_new++;
    if (rx) *rx = NULL;
    if (tx) *tx = &chan;
    return 0;
}

esp_err_t i2s_channel_init_std_mode(i2s_chan_handle_t handle, const i2s_std_config_t *config) {
    (void)handle;
    (void)config;
    return fail_init ? -1 : 0;
}

esp_err_t i2s_channel_enable(i2s_chan_handle_t handle) {
    (void)handle;
    n_enable++;
    return fail_enable ? -1 : 0;
}

esp_err_t i2s_channel_disable(i2s_chan_handle_t handle) {
    n_disable++;
    last_disable = handle;
    return 0;
}

esp_err_t i2s_del_channel(i2s_chan_handle_t handle) {
    n_del++;
    last_del = handle;
    return 0;
}

esp_err_t i2s_channel_write(i2s_chan_handle_t handle, const void *src, size_t size, size_t *written,
                            uint32_t timeout) {
    (void)handle;
    (void)src;
    (void)timeout;
    if (written) *written = size;
    return 0;
}

QueueHandle_t xQueueCreate(UBaseType_t length, UBaseType_t item_size) {
    (void)length;
    (void)item_size;
    n_qcreate++;
    return fail_queue ? NULL : (QueueHandle_t)&queue_obj;
}

BaseType_t xQueueReceive(QueueHandle_t queue, void *item, TickType_t wait) {
    (void)queue;
    (void)item;
    (void)wait;
    return pdFALSE;
}

BaseType_t xQueueSend(QueueHandle_t queue, const void *item, TickType_t wait) {
    (void)queue;
    (void)item;
    (void)wait;
    return pdFALSE;
}

UBaseType_t uxQueueMessagesWaiting(QueueHandle_t queue) { (void)queue; return 0; }

void vQueueDelete(QueueHandle_t queue) {
    n_qdel++;
    last_qdel = queue;
}

BaseType_t xTaskCreatePinnedToCore(void (*fn)(void *), const char *name, uint32_t stack,
                                   void *arg, UBaseType_t priority, TaskHandle_t *handle, int core) {
    (void)fn;
    (void)name;
    (void)stack;
    (void)arg;
    (void)priority;
    (void)core;
    n_task++;
    if (handle) *handle = NULL;
    return fail_task ? pdFALSE : pdPASS;
}

void vTaskDelay(TickType_t ticks) { (void)ticks; }

static int failures;

static void check(const char *name, int ok, const char *detail) {
    printf("%-22s %s%s%s\n", name, ok ? "PASS" : "FAIL", detail && *detail ? "  " : "", detail ? detail : "");
    if (!ok) failures++;
}

static void pins(i2s_player_pins *p) {
    p->mclk = 12;
    p->bclk = 13;
    p->ws = 14;
    p->dout = 16;
    p->sample_rate = 24000;
}

int main(void) {
    i2s_player_pins p;
    pins(&p);

    /* 1. init_std_mode fails: -2, the channel is deleted once and tx is cleared, so a
          second start with everything succeeding must get a fresh channel and work. */
    reset_counters();
    fail_init = 1;
    int rc = i2s_player_start(&p);
    char detail[160];
    snprintf(detail, sizeof detail, "rc=%d del=%d disable=%d", rc, n_del, n_disable);
    check("init_std_mode fail", rc == -2 && n_del == 1 && last_del == &chan && n_disable == 0, detail);

    reset_counters();
    rc = i2s_player_start(&p);
    snprintf(detail, sizeof detail, "rc=%d new=%d del=%d", rc, n_new, n_del);
    check("restart after init", rc == 0 && n_new == 1 && n_del == 0 && i2s_player_pending() == 0, detail);

    /* 2. enable fails: same contract as init. */
    reset_counters();
    fail_enable = 1;
    rc = i2s_player_start(&p);
    snprintf(detail, sizeof detail, "rc=%d del=%d disable=%d", rc, n_del, n_disable);
    check("enable fail", rc == -2 && n_del == 1 && last_del == &chan && n_disable == 0, detail);

    reset_counters();
    rc = i2s_player_start(&p);
    snprintf(detail, sizeof detail, "rc=%d new=%d del=%d", rc, n_new, n_del);
    check("restart after enable", rc == 0 && n_new == 1 && n_del == 0 && i2s_player_pending() == 0, detail);

    /* 3. queue creation fails: -3, channel disabled then deleted. */
    reset_counters();
    fail_queue = 1;
    rc = i2s_player_start(&p);
    snprintf(detail, sizeof detail, "rc=%d disable=%d del=%d qdel=%d", rc, n_disable, n_del, n_qdel);
    check("queue create fail", rc == -3 && n_disable == 1 && last_disable == &chan &&
                                   n_del == 1 && last_del == &chan && n_qdel == 0, detail);

    /* 4. task creation fails: -3, queue deleted, channel disabled then deleted. */
    reset_counters();
    fail_task = 1;
    rc = i2s_player_start(&p);
    snprintf(detail, sizeof detail, "rc=%d qdel=%d disable=%d del=%d", rc, n_qdel, n_disable, n_del);
    check("task create fail", rc == -3 && n_qdel == 1 && last_qdel == (QueueHandle_t)&queue_obj &&
                                  n_disable == 1 && last_disable == &chan &&
                                  n_del == 1 && last_del == &chan, detail);

    /* 5. everything succeeds: 0, nothing torn down, one queue and one task. */
    reset_counters();
    rc = i2s_player_start(&p);
    snprintf(detail, sizeof detail, "rc=%d new=%d qcreate=%d task=%d del=%d", rc, n_new, n_qcreate, n_task, n_del);
    check("full success", rc == 0 && n_new == 1 && n_qcreate == 1 && n_task == 1 &&
                              n_del == 0 && n_disable == 0, detail);

    if (failures) {
        printf("i2stest: %d case(s) FAIL\n", failures);
        return 1;
    }
    printf("i2stest: 6 cases, all pass\n");
    return 0;
}
