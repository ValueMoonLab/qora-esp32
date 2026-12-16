// M5Stack Cardputer: the speaker is an NS4168 mono Class-D amplifier with a built-in I2S receiver,
// so there is no codec to configure and no MCLK to generate -- BCLK, LRCLK and DOUT are enough.
// Pins (M5 PinMap, Cardputer v1/v1.1): BCLK 41, LRCLK 43, DOUT 42, IR transmit 44. The single
// WS2812 is on 21. Grove is 2/1, the keyboard matrix sits behind a 74HC138 on 10/13/15/3..7.
// The volume register the ES8311 build had does not exist here, so gain is applied in software.
// NOTE: this board is an ESP32-S3FN8 -- 8 MB of flash and no PSRAM. Everything the engine allocates
// has to come out of internal RAM, which is why boards/cardputer/sdkconfig.defaults turns
// CONFIG_SPIRAM off and boards/cardputer/partitions.csv keeps the whole table inside 8 MB.
#include "board.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "i2s_player.h"
#include "ws2812.h"

#define SPK_BCLK 41
#define SPK_WS 43
#define SPK_DOUT 42
#define LED_PIN 21
#define LED_COUNT 1
#define LED_BRIGHTNESS 60.0f      // the Cardputer LED is aimed at your face

static ws2812 *leds;
static float gain = 0.5f;         // volume 50

// The LED fades with the level instead of switching: one LED cannot show a bar graph anyway.
static void meter(float rms) {
    static float shown;
    static uint8_t last;
    float db = rms > 1e-6f ? 20.0f * log10f(rms) : -120.0f;
    float target = (db - (-45.0f)) / (-9.0f - (-45.0f));
    target = target < 0 ? 0 : target > 1 ? 1 : target;
    shown = target > shown ? target : (shown - 0.06f > target ? shown - 0.06f : target);
    uint8_t now = (uint8_t)(shown * shown * LED_BRIGHTNESS);
    if (now == last) return;
    last = now;
    ws2812_set(leds, 0, 0, now, 0);
    ws2812_show(leds);
}

const char *board_name(void) { return "cardputer"; }

int board_init(int volume) {
    // mclk stays unused: the NS4168 recovers its clock from BCLK/LRCLK.
    i2s_player_pins pins = {.mclk = -1, .bclk = SPK_BCLK, .ws = SPK_WS, .dout = SPK_DOUT, .sample_rate = 24000};
    if (i2s_player_start(&pins)) return -2;
    gain = volume / 100.0f;
    leds = ws2812_new(LED_PIN, LED_COUNT);
    if (leds) {
        ws2812_show(leds);
        i2s_player_set_meter(meter);
    } else {
        printf("leds: RMT setup failed, no level meter\n");
    }
    printf("audio: ready (24 kHz NS4168, volume %d)\n", volume);
    return 0;
}

void board_play(int16_t *pcm, int n) {
    if (gain < 0.999f)
        for (int i = 0; i < n; i++) pcm[i] = (int16_t)(pcm[i] * gain);
    i2s_player_play(pcm, n);
}

// No hardware volume: the amplifier is fixed-gain, so scale the samples that follow.
int board_set_volume(int volume) {
    if (volume < 0 || volume > 100) return -1;
    gain = volume / 100.0f;
    return 0;
}

void board_beep(int hz, int ms) { i2s_player_beep(hz, ms); }
void board_show_text(const char *text) { (void)text; }   // no screen
