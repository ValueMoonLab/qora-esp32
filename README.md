# qora-esp32 — 在 ESP32-S3 上运行的中文 TTS

把一句话打到串口，板子就直接念出来。qora-esp32 是一个从零写的推理引擎，在
**[M5Stack Cardputer](https://docs.m5stack.com/en/core/Cardputer)（ESP32-S3FN8：8 MB flash，**
**无 PSRAM）** 上跑完整个中文文本到喇叭的路径：分句、中文音素前端（dizione 表式前端）、
约 450 万参数、4.6 MB 的 int8（W8A8）语音模型，以及 I2S 喇叭输出。烧录之后不需要电脑、不需要
云端，也不需要 PSRAM。

架构血统来自 [tiny-voca](https://github.com/n4ze3m/tiny-voca)（模型家族）和
[ngxson/tiny-voca-esp32s3](https://github.com/ngxson/tiny-voca-esp32s3)（英文 ESP32-S3 移植）；
中文模型来自 **[ValueMoonLab/qora-voca-zh](https://github.com/ValueMoonLab/qora-voca-zh)**，
训练数据、模型卡与许可链都在那个仓库。

> qora-esp32 runs a ~4.5M-parameter Chinese text-to-speech model on an ESP32-S3 (M5Stack
> Cardputer, 8 MB flash, **no PSRAM**) with an int8 tensor engine and a table-only Mandarin
> front end. It descends from tiny-voca and tiny-voca-esp32s3; the Mandarin checkpoint lives in
> [ValueMoonLab/qora-voca-zh](https://github.com/ValueMoonLab/qora-voca-zh).

## 支持的板子

| 板子 | `BOARD` | 状态 |
|---|---|---|
| [M5Stack Cardputer](https://docs.m5stack.com/en/core/Cardputer)（ESP32-S3FN8，8 MB flash，无 PSRAM） | `cardputer` | 主打，中文 / 无 PSRAM 配置 |
| [Waveshare ESP32-S3-AUDIO-Board](https://www.waveshare.com/wiki/ESP32-S3-AUDIO-Board)（8 MB octal PSRAM） | `waveshare_s3_audio` | 兼容，英文上游路径 |

Cardputer 没有 PSRAM：引擎用 tile=4、vocoder 块 1024，并把逐帧内存压进约 176 KB 的内 RAM
arena；长段落按标点/递归切分，单字永远装得下。Waveshare 板保留原来基于 PSRAM 的大 tile，
既跑英文模型也跑中文模型。

## 快速开始

需要一块支持的板子和一根 USB-C 线。仓库本身**不带大文件**；固件与模型由下面的工具产出，或从
[发布页（GitHub Releases）](https://github.com/ValueMoonLab/qora-esp32/releases)下载（当前版本 **v1.1.0**，固件版本串同为 `1.1.0`，前端含 `zh_tn` 混排归一化）。下面的烧录假定 `out/hf/` 已由发布页或 `tools/release.py` 准备好。

```bash
git clone https://github.com/ValueMoonLab/qora-esp32 && cd qora-esp32
pip install -r requirements.txt
```

中文模型文件有两个：`out_zh/tvoca.bin`（int8 权重与静态激活 scale）和
`out_zh/phonemizer_zh.bin`（中文前端数据，约 1 MB）。它们由
`tools/export_zh.py` 和 `tools/pack_zh_front.py` 从 qora-voca-zh 的 checkpoint 生成
（详见 [AGENTS.md](AGENTS.md)）。

烧录 Cardputer（`firmware.bin` 是合并后的 bootloader + 分区表 + 应用，由 `tools/release.py`
产出到 `out/hf/<board>/`，偏移照
`firmware/boards/cardputer/partitions.csv`）：

```bash
esptool write-flash 0x0 out/hf/cardputer/firmware.bin \
                     0x110000 out/hf/tvoca.bin \
                     0x5B0000 out/hf/phonemizer_zh.bin
./monitor.sh
```

然后输入一句话：

```
tts> 你好，这是一台能说话的卡片电脑。
```

## 控制台命令

串口 115200，`monitor.sh` 会自动探测端口。控制台支持以下命令（以
`firmware/main/main.c` 为准）：

| 命令 | 作用 |
|---|---|
| 任意中文 / 英文文本 | 直接合成并朗读 |
| `voice F2` / `voice M2` / `voice M3` | 切换音色（中文模型有三个） |
| `vol N` | 音量，0–100 |
| `beep` | 喇叭自检 |
| `prof` | 开关逐句耗时统计 |
| `TEST` | 跑 flash 里的测试向量并与引擎比对（需要 testvec 分区） |
| `mmbench` | 内存 / 带宽微基准（无 PSRAM 的板子会说明跳过） |
| `PHON <text>` | 只看音素，不合成 |
| `SYN <voice> <seed> <n> <id,id,...> <stress,stress,...>` | 用给定 token 直接合成，调试用 |

一句话的开头大约一秒后出声；长段落会被自动切分。单块受板子的内存预算限制，Cardputer 上约
42 帧（实测最坏单字 42 帧），Waveshare 上约 1400 帧。

## 从源码构建

Windows（CMD，默认 `cardputer`；可用环境变量覆盖 `IDF_PATH` / `IDF_TOOLS_PATH`）：

```bat
build_zh.bat cardputer
```

macOS / Linux（`run.sh` 会 build、flash、打开串口抓日志；`--data` 顺带烧模型与前端）：

```bash
cd firmware
BOARD=cardputer ./run.sh --data
```

两者都传 `-DTV_ZH_FRONTEND=ON`（纯 C 前端，不编译 dizione 的 C++ 与 5.4 MB 词典）。需要
[ESP-IDF](https://docs.espressif.com/projects/esp-idf/) v6.1。技术细节、模型导出、发布流程都在
[AGENTS.md](AGENTS.md) 和 [PORTING-ZH.md](PORTING-ZH.md)。

## 许可

Apache-2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。`third_party/dizione` 来自
[audio.cpp](https://github.com/0xShug0/audio.cpp)（Apache-2.0）；架构来自 tiny-voca
（Apache-2.0）；中文权重是 ValueMoonLab 在 qora-voca-zh 中从零训练的原创工作（Apache-2.0）。
[PROVENANCE.md](PROVENANCE.md) 记录了本移植相对上游的改动、每项结论的测量方式，以及普通话
权重的完整许可链（2026-12-17 复核：原创、Apache-2.0、合成数据训练，细节见 `qora-voca-zh`）。
