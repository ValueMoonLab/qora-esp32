---
license: apache-2.0
pipeline_tag: text-to-speech
language:
- zh
tags:
- esp32
- esp32-s3
- embedded
- int8
- chinese
---

# qora-esp32 — 中文 TTS for the ESP32-S3

Prebuilt firmware and model for [qora-esp32](https://github.com/ValueMoonLab/qora-esp32): a
~4.5M-parameter Mandarin text-to-speech model running entirely on an ESP32-S3 (int8 tensor engine,
table-only front end, I2S speaker). The primary target is the **M5Stack Cardputer (ESP32-S3FN8,
8 MB flash, no PSRAM)**; the Waveshare ESP32-S3-AUDIO-Board (8 MB octal PSRAM) is also supported.

The Mandarin checkpoint is original work of
[ValueMoonLab/qora-voca-zh](https://github.com/ValueMoonLab/qora-voca-zh), trained from scratch
(Apache-2.0). The architecture descends from
[tiny-voca](https://github.com/n4ze3m/tiny-voca) and
[tiny-voca-esp32s3](https://github.com/ngxson/tiny-voca-esp32s3); this release does **not**
redistribute either project's weights.

## 文件与烧录偏移

### M5Stack Cardputer (`cardputer`)

| 文件 | Flash 偏移 | 说明 |
|---|---|---|
| `cardputer/firmware.bin` | `0x0` | bootloader + 分区表 + 应用（中文前端，无 PSRAM） |
| `tvoca.bin` | `0x110000` | int8 中文 TTS 模型（约 4.83 MB） |
| `phonemizer_zh.bin` | `0x5B0000` | 中文前端表数据（约 1 MB） |

```bash
esptool write-flash 0x0 cardputer/firmware.bin 0x110000 tvoca.bin 0x5B0000 phonemizer_zh.bin
```

### Waveshare ESP32-S3-AUDIO-Board (`waveshare_s3_audio`)

| 文件 | Flash 偏移 | 说明 |
|---|---|---|
| `waveshare_s3_audio/firmware.bin` | `0x0` | bootloader + 分区表 + 应用 |
| `tvoca.bin` | `0x210000` | 同一个 int8 模型 |
| `phonemizer_zh.bin` | `0x910000` | 同一个中文前端数据 |
| `test0_dev.bin` | `0x810000` | 可选：`TEST` 控制台命令的测试向量（仅此板有 testvec 分区） |

烧录后打开串口（115200，或仓库的 `monitor.sh`），输入任意中文即可：
`voice F2|M2|M3` 换音色，`vol N` 调音量，命令表见仓库 README。

## 校验

SHA-256：

SHA256_TABLE

构建自 GitHub commit `COMMIT`。

## 许可与来源

Apache-2.0。见本目录的 `LICENSE`、`NOTICE` 与 `PROVENANCE.md`；`licenses/` 保留了第三方许可证。
中文权重是 [ValueMoonLab/qora-voca-zh](https://github.com/ValueMoonLab/qora-voca-zh) 从零训练的
原创工作（Apache-2.0），训练数据、模型卡与完整许可链见该仓库。分发本模型容器
（`tvoca.bin`、`phonemizer_zh.bin`）时请一并附带 `NOTICE` 与 `LICENSE`。
