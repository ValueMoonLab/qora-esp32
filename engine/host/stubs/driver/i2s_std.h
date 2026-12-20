/* Minimal I2S standard-mode stubs for i2stest (WO4 C).  Only what
   firmware/drivers/i2s_player.c touches; the functions are implemented in i2stest.c. */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef int esp_err_t;
typedef int i2s_port_t;
typedef struct i2s_stub_channel *i2s_chan_handle_t;

#define I2S_NUM_0 0
#define I2S_ROLE_MASTER 0
#define I2S_GPIO_UNUSED (-1)
#define I2S_DATA_BIT_WIDTH_16BIT 16
#define I2S_SLOT_MODE_MONO 1
#define I2S_MCLK_MULTIPLE_256 256

typedef struct {
    i2s_port_t id;
    int role;
    uint32_t dma_desc_num;
    uint32_t dma_frame_num;
    int auto_clear;
} i2s_chan_config_t;

#define I2S_CHANNEL_DEFAULT_CONFIG(port, role_) \
    { .id = (port), .role = (role_), .dma_desc_num = 0, .dma_frame_num = 0, .auto_clear = 0 }

typedef struct {
    uint32_t sample_rate_hz;
    int mclk_multiple;
} i2s_std_clk_config_t;

#define I2S_STD_CLK_DEFAULT_CONFIG(rate) { .sample_rate_hz = (rate), .mclk_multiple = 0 }

typedef struct {
    int data_bit_width;
    int slot_mode;
} i2s_std_slot_config_t;

#define I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(bits, mode) \
    { .data_bit_width = (bits), .slot_mode = (mode) }

typedef struct {
    int mclk, bclk, ws, dout, din;
} i2s_std_gpio_config_t;

typedef struct {
    i2s_std_clk_config_t clk_cfg;
    i2s_std_slot_config_t slot_cfg;
    i2s_std_gpio_config_t gpio_cfg;
} i2s_std_config_t;

esp_err_t i2s_new_channel(const i2s_chan_config_t *config, i2s_chan_handle_t *tx, i2s_chan_handle_t *rx);
esp_err_t i2s_channel_init_std_mode(i2s_chan_handle_t handle, const i2s_std_config_t *config);
esp_err_t i2s_channel_enable(i2s_chan_handle_t handle);
esp_err_t i2s_channel_disable(i2s_chan_handle_t handle);
esp_err_t i2s_del_channel(i2s_chan_handle_t handle);
esp_err_t i2s_channel_write(i2s_chan_handle_t handle, const void *src, size_t size, size_t *written,
                            uint32_t timeout);
