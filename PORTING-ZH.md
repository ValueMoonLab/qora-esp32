# Porting qora-voca-zh (Chinese) to ESP32-S3

Status: **model side validated on PC; on-device Chinese front end in progress.**
This is the route where the 4.5M Chinese checkpoint reuses the English ESP32-S3 port
(`engine/` + `firmware/`) instead of writing a new runtime.

## What is proven (no hardware needed)

| check | result |
|---|---|
| Chinese checkpoint → TVQ1 int8 container | `out_zh/tvoca.bin` **4.83 MB** (4.48 MB int8, 335 tensors), fits the 7 MB model partition at `0x210000` |
| quantization penalty vs fp32 (12-sentence Chinese calibration set) | mel L1 **1.07 dB**, F0 **6.4 cents**, voicing flips **0.34%**, duration agreement **98%** — same order as the published English penalty (1.2 dB / 11 cents) |
| reference C engine (`engine/host/tvhost.exe`) runs the Chinese container | 49 tokens → 290 frames → 3.09 s audio, **QACC saturations 0** |
| production path (no debug hook) vs validated path | **audio bit-identical** |
| vocoder with golden features fed in | mel L1 **0.66 dB**, F0 **0.0 cents**, corr **1.0000** → container/weight layout is correct for the Chinese tensors |
| full C run vs Python golden | mel L1 **1.39 dB**, F0 **10.3 cents**, 0 voicing flips; 13.9% of int8 activation codes differ by ±1 LSB, first appearing at `prosody_stack.blocks.0.ln1` |

The remaining difference is float-operation ordering in the fused epilogue, not a porting bug:
encoder blocks are bit-exact (`0 off`), durations match exactly, and the vocoder run from
identical inputs is bit-exact.

## Engine changes needed for a second language

The engine hardcoded the *English* symbol table in four places. All four are now read from the
container, so one binary serves both `tvoca.bin` files:

1. `tokens.weight` / `stress.weight` row counts → `get_rows()` from the container shape
   (Chinese: 45 vocab / 6 stress, English: 76 / 3).
2. phone and vowel id boundaries → new int32 tensor `vocab.meta = [first_phone, first_vowel]`
   (Chinese 18/38, English fallback 17/43 when absent).
3. voice count → row count of `voices.weight` (Chinese ships **F2, M2, M3**; English F2, M2).
4. `firmware/main/main.c`: the `SYN:` escape path bounds (`ids < 76`, `stress < 3`) and the
   hardcoded `"M2"`/`voice_id > 1` checks now use the model metadata; `voice <name>` accepts the
   third voice.

Host build on Windows/MinGW needs `engine/host/mingw_shim.h` (upstream's `make` target assumes
glibc): `gcc -include mingw_shim.h main.c ../tv.c ../tv_dsp.c ../tv_kernels_ref.c -lm`.
Note `posix_memalign` must stay `malloc`-backed there — `_aligned_malloc` paired with `free()`
in `tv_free` corrupts the UCRT heap (crashes inside `RtlFreeHeap`).

## What is NOT portable: the Chinese text front end

`zh_text.py` needs `pypinyin` (**3.7 MB** of JSON dictionaries) + `jieba` (**43.1 MB**), and the
phonemizer runs in Python on the host — the S3 firmware calls a C++ `dizione` phonemizer compiled
from the English data. Feeding text over Bluetooth is not an option either: `main.c` runs
`tvp_phonemize` on the device, and the English partition costs 5.4 MB of a 16 MB flash, so a
46 MB Python dependency cannot be shipped.

Plan (in progress, `tools/build_zh_front.py` → `out_zh/phonemizer.bin`):

* bake the single-char default readings (pypinyin `pinyin_dict`) into a 2-byte-per-char table
  (~40 KB for the common CJK block);
* bake the phrase readings that *differ* from the naive char-by-char reading (the polyphone set
  from `phrases_dict`) into one longest-match table that doubles as the word list — this replaces
  jieba segmentation with the same greedy longest match pypinyin itself uses;
* port `SYMBOLS`/`INITIAL_MAP`/`FINAL_MAP`/`ZERO_INITIAL`/tone sandhi/pause rules (pure tables);
* accept against the Python gold over `data/corpus/sentences.jsonl` (10k sentences):
  **≥99.5% token agreement, ≥97% on polyphone words**, then verify the C implementation
  reproduces the Python output byte-for-byte on the host build before flashing.

## Runtime budget on the Waveshare ESP32-S3-AUDIO-Board

* model 4.83 MB in a 7 MB partition ✓
* Chinese front end target <1 MB in the 7 MB phonemizer partition ✓ (English uses 5.4 MB)
* PSRAM: ~2.7 kB per frame → **~2780 frames ≈ 29.6 s** on an 8 MB board, while the Chinese config
  allows `max_frames = 3000` (32 s). Keep `opt.max_frames` inside the board budget and rely on the
  existing comma-splitting; long text must be chunked upstream (the PC path uses
  `MAX_LENGTH_FOR_GEN = 150` tokens plus 3.5 s synthesis chunks).
* measured reference-C host cost: 3.09 s of audio in 0.78 s; the S3 PIE kernels are the on-device
  number to confirm (English board: RTF 0.75, ~700 MMAC/s, first audio ~1 s).

## Chinese front end: what shipped (done)

`tools/build_zh_front.py` → `out_zh/zh_tables.json` → `tools/pack_zh_front.py` →
`out_zh/phonemizer_zh.bin` (**980 KB**, 6 MB partition) → `firmware/main/phonemize_zh.c`, which
implements the same `tvp_init/tvp_phonemize/tvp_reset/tvp_ready` seam as `phonemize.cpp`, so
`main.c` is untouched. Build it with `-DTV_ZH_FRONTEND=ON` (`build_zh.bat`), which drops
`phonemize.cpp` + the 5.4 MB `dizione` dictionary and the C++ runtime from the image.

Tables only, no runtime dictionary: WORDS 10385 entries (1700 corpus words + 8685 polyphone phrases
that differ from the naive reading, found by scanning 45166 candidates), CHARS 20921 entries, all
sorted by UTF-8 bytes so the device binary-searches with `memcmp`. Tokens are packed `id | tone<<16`
into int32. Nothing is hardcoded in C — `zh.meta` (16 int32 slots) carries ids, sizes, the CJK range,
`first_phone = 18` and `n_seg`, so re-baking a table never needs a recompile.

Acceptance, three-way, on `data/corpus/sentences.jsonl` (`tools/zh_accept.py --n 4000`):

| comparison | tokens | exact sentences |
|---|---|---|
| C vs Python table algorithm (porting fidelity) | **100.0000%** | **100.0000%** |
| C vs PC gold (`pypinyin` + full `jieba`) | **99.9670%** | **98.8000%** |
| table algorithm vs PC gold, whole 10696-sentence corpus | 99.9721% | 98.9342% |

Gate was ≥99.5% / ≥97%: passed, and the port itself is loss-free.

### Negative result: a frequency-word segmentation table makes it worse

The residual disagreement is entirely extra/missing `<sp>` (word boundaries), never a wrong reading —
verified by diffing token alignments. The obvious fix was to bake jieba's `dict.txt` top-100k CJK
words (2..8 chars, reading-free) as `zh.seg.key/koff` so the device keeps `<sp>` out of them. Measured
on the full corpus, exact-sentence agreement with gold went **98.93% → 93.07%** and token agreement
**99.9721% → 99.7526%**, for +869 KB packed. Reason: the device does greedy longest-match, gold does
jieba's DAG max-probability + HMM, so the frequency table *merges* spans jieba splits (`粉红墙`,
`一十一`, `先把油`) and injects wrong boundaries — a bigger error class than the one it removed. Closing
the remaining ~1% would mean porting Viterbi+HMM (and the log-frequency table) to the device, which is
not worth 1.07 points of `<sp>` placement. So `--seg-limit` defaults to **0**, `zh.seg.*` is absent,
and `phonemize_zh.c` treats an absent table as "no hints" (the seam stays for a real segmentation
table later).

### Board build: it compiles and links on ESP32-S3 (done)

`idf.py -B build/waveshare_s3_audio -DBOARD=waveshare_s3_audio -DTV_ZH_FRONTEND=ON build` passes with
the project's `-Werror` on ESP-IDF **v6.1.1** / xtensa gcc 15.2.0. Measured:

| | |
|---|---|
| app image | `tv_fw.bin` 310,432 B (0x4bca0) in a 2 MB partition → 85% free |
| bootloader | 22,128 B → 32% free |
| DIRAM | 107,998 / 341,760 B used (31.6%), 233,762 B remain |
| flash code / data | 170,008 B / 64,496 B |
| objects | `phonemize_zh.c.obj`, `tv*.c.obj`, `kernels_s3.S.obj`; **no dizione/C++** — the 5.4 MB saving holds |

One real porting bug came out of the xtensa compiler that MinGW never flagged: `%u` against a
`uint32_t` (which is `long unsigned int` on this target) in the `voices.weight` row check of
`engine/tv.c` — fixed with an `(unsigned)` cast. `main.c`'s multi-voice patch compiled clean.

Building without a CMD shell (this machine's shell is git-bash, and every IDF `.bat` plus
`idf_tools.py` abort if `MSYSTEM` is present) goes through the driver in
`idf_build.py`: strip `MSYSTEM/MSYSCON/MINGW_PREFIX/MACHTYPE/OSTYPE`, run
`idf_tools.py export --format key-value` with the *system* python, then execute
`idf.py` with the IDF venv python (`%IDF_TOOLS_PATH%\python_env\idf6.1_py3.11_env\Scripts\python.exe`).
Using the wrong interpreter is what produces the misleading
"use idf.py only in an ESP-IDF shell environment" message. Submodule content (flat gitee clone has
none; recursive git clone dies with `curl 56 schannel`) comes from
`idf_subs2.py`: per-submodule SHA from `git submodule status`, codeload tarball via `curl -C -`,
retry, flatten the `<repo>-<sha>/` prefix.

### Still open

* flashing + on-device numbers: RTF, PSRAM frame budget, and listening checks on the hard cases
  (多音字 重庆/银行/还了, digit strings, `《稻香》`, Latin mixed into Chinese) — needs the board;
* the buzzy/electronic timbre is a spectrum-and-training-data ceiling (host engine vs PC is
  0.88 dB mel L1, 2.8 cents F0, 0.00% voicing flips — quantization is not the bottleneck), not a
  porting bug.

## Cardputer 上板实测（ESP32-S3FN8：8 MB flash，无 PSRAM）

板级三件套在 `firmware/boards/cardputer/`：`board.c`（NS4168 直推 I2S，**BCLK 41 / LRCLK 43 / DOUT 42，
无 MCLK**——`i2s_player` 传 `mclk = -1` 即 `I2S_GPIO_UNUSED`；音量转软件增益；单颗 WS2812 在 GPIO 21）、
`partitions.csv`（`factory 1M@0x10000 / model 0x4A0000@0x110000 / phonemizer 1M@0x5B0000`，砍掉
`testvec`：`main.c` 只把它当可选项）、`sdkconfig.defaults`（`FLASHSIZE_8MB` + `# CONFIG_SPIRAM is not set`
+ `CONFIG_ESP_SYSTEM_PANIC_PRINT_HALT=y`）。`tv_fw.bin` = 0x455c0 B；6.1 MB 资产经 NAS 串口 34 s 烧完，
push 端 md5 与设备端 `Hash of data verified` 双校验。

三条决定性结论：

1. **启动正常**：8 MB QIO@80M、分区表逐条与 csv 一致、`heap: internal 244616 (largest block 225280), PSRAM 0`。
2. **表化中文前端在真硬件上与 host gold 逐 token 完全一致**——4/4 句（15/32/25/32 tokens，0.2–0.5 ms/句），
   含多音字硬例（重庆/银行/还了）、数字串 `2026年9月23日…12.5元`、书名号 `《稻香》`。
3. `audio: ready (24 kHz NS4168, volume 50)`，两次 `beep` 无 I2S 报错 → 扬声器通路初始化成功（可闻性需人耳确认）。

顺带挖出两个与板子无关、任何内存紧张目标都会中的真 bug（已修）：

* `engine/tv.c:98`（`calloc` bias）与 `:144`（`malloc(softmax_n)`）都没判空，失败即写地址 0，
  现场是 `StoreProhibited / EXCVADDR=0` 的 boot loop——不是 OOM 报错，是静默踩空；
* `main.c` 原先 model 初始化失败就 `goto done`，控制台根本不出来。现在降级为「仅前端 + 音频」继续可用。

内存账（这块板为什么出不了声，实测数字）：

* 加载期内部 RAM：`tv_linear_prepare` 的 scale+raw_pre+pre ≈186 KB、bias ≈62 KB、softmax LUT ≈99 KB
  ≈ **347 KB**，而可用只有 244 KB——实测崩在最后一笔 144 B 上，届时堆只剩 **300 B**；
* `softmax_n = ceil(log 254 / (s_q·s_k/√48)) + 1`，11 个 block 各 4.3–13.7 KB，合计 99,300 B（由
  `out_zh/tvoca.bin` 的 `.q.max/.k.max` 实算，脚本 `tools/lut_size.py`）；
* 运行期 tile 缓冲由 `engine/tv.c:343` 的 `TV_TILE 64` 决定 = **684,544 B**；压到 8 也要 89.6 KB，
  外加 ≈7.5 KB/帧 → 即使加载塞得下，也只够 0.1–0.2 s 音频。

→ **S3FN8 的定位是「前端 + 音频通路」验证板；出声合成必须换有 PSRAM 的板子。**

## 内存可压缩性实测（host，`tools/mem_model.py` + tile 扫描）

`tools/mem_model.py`（按 `tv_kernels_s3.c:73/77/78`、`tv.c:98/144`、`tv.c:394-408` 的真实分配逐项算）：

| 项 | 字节 | 性质 |
|---|---|---|
| scale 72,064 + raw_pre 16,896 + pre 16,896 + bias 71,960 | **177,816** | 全部由 flash 里的 `ws/b/pre` 推导，可在导出时烘进容器 |
| softmax LUT（11 块） | **101,639** | 由 `q.max/k.max` 推导，同上 |
| 常驻合计 | **279,455** | 本板只有 244,616 → 与实测崩在 `vocoder.noise.b`（144 B）时剩 300 B 完全吻合 |
| tile 缓冲 `TV_TILE` | 64→684,544 / 16→174,592 / 8→89,600 / 4→47,104 | 纯工作内存 |
| 每帧（整句驻留） | 768 B/pos = **70.3 KB/秒音频** | `q8+kh+vt+cos_t+sin_t`（`tv.c:394-396/403-404`），这才是长句杀手 |

**关键实测：`TV_TILE` 改小是免费的。** `engine/host` 以 `-DTV_TILE=4/8/16/64` 各编一份（`TV_TILE` 已改成
`#ifndef` 可覆盖，另加 `clock_shim.c` 提供本 MinGW 缺失的 `clock_gettime64`），同一输入合成同一句，
四个 WAV **md5 完全相同**（`11f6cb408bdec346047a1bda1f4dd022`），host 耗时也不随 tile 变化
（0.80–0.88 s / 3.09 s 音频，matmul 占 94.5%）。→ 降 tile 不改一个 bit 的输出，只降内存。

由此 S3FN8 的可行路径变成三步，且第 1、2 步代价已知：

1. 常驻 279,455 B 烘进容器只读数据（改导出器 + `tv_linear_prepare`/`load_block` 直读 mmap）→ 省 ≈273 KB；
2. `TV_TILE` 64→8 → 省 595 KB，**输出逐字节不变**；
3. 整句 `q8/kh/vt/cos/sin` 改滑窗或分句（768 B/pos）→ 唯一有音质风险的一步，需要重新对拍。

做完 1+2 后剩余预算：244,616 − 89,600 = 155,016 B ≈ **2.15 秒音频**的整句缓冲，长句仍需第 3 步。

## 电音定位（同一次 host 对拍里的分布）

`tvhost` 自带与 golden 的逐张量对比：`audio` 相关 0.910、int8 码 13.92% 不同，误差沿堆叠放大，
最脏的是最后一个声学块（`acoustic_stack.blocks.4.attn` max diff **80**、`gelu` 51、`pre` 22），
而 mel 域差异很小（此前测得 0.88 dB / 2.8 cents / 0.00% voicing flips）。声码器条目是
`vocoder.harmonic`(98) + `vocoder.noise`(36) + cepstrum/STFT/pulses —— 脉冲激励 + 倒谱滤波的
source-filter 结构，金属味的结构性来源。两个可分头验证的方向：
① 第 5 个声学块的注意力/softmax LUT 数值范围（`log(254)` 截断是否咬到了真实 score 范围）；
② 声码器本身（换不掉就只能靠后处理压高频栅格）。

## 去电音：度量已建，归因已定（2026-12-16）

**度量**（`tools/buzz_quality.py`，24 kHz，滑音免疫版）：把每个声门周期重采样到 L=2^k 点（L≥2·fmax/f0），
nth 次谐波必定落在第 n·nper 个 bin，所以「谐波能量 ÷ 周期失谐能量」不再被音高滑动污染。
F0 用 30 ms 窗、倒 cepstrum 用 45 ms 窗、周期平均只用 **3 个周期**（≈13 ms，短于声码器 10.7 ms 参数帧的两倍；
用 14 个周期会把包络变化算成噪声，这是第一版给出的假 hnr）。

合成锚点（`tools/glide_anchors.py`，纯谐波零噪声）给出的标尺：

| 样本 | cpp_db | hnr_db | hn_1_4 | hn_4_8 | hn_8_12 | flat4k_db |
|---|---|---|---|---|---|---|
| ref_g000 无滑音 | 9.54 | 36.5 | **+31.5** | **+23.2** | +10.9 | -41.2 |
| ref_g012 12% 滑音 | 3.70 | 29.2 | +19.4 | +12.4 | +5.0 | -24.2 |
| ref_buzzy 梳+噪声 | 3.33 | 20.4 | +19.4 | +10.0 | +5.2 | -8.8 |
| **golden.wav** Python 参考 | 2.08 | 18.5 | **+2.8** | **-1.1** | -2.9 | -6.4 |
| **g100.wav** C int8 引擎 | 2.09 | 19.0 | **+2.7** | **-1.1** | -3.2 | -6.4 |
| nas_F2.wav（float ONNX） | 1.99 | 15.9 | +2.7 | -0.9 | -2.4 | -6.2 |

**归因（三条独立证据同向）**：
1. 同一 test0.bin、同一 noise 数组、同一文本：Python golden 与 C int8 引擎的每个指标差 ≤0.5 dB →
   **电音与移植无关**（`tools/dump_golden.py out_zh/test0.bin audio out_zh/golden.wav` 可复现）。
2. `--noise-gain 0`（`tv_set_noise_gain`，把噪声激励支路整体关掉，1.0 时输出与 host.wav **逐字节相同**）：
   hn_1_4 只从 +2.7 升到 +4.3 → **模型的噪声支路不是元凶**，失谐住在谐波支路。
3. 谐波梳抑制器（`tools/debuzz.py`，在谐间压 -12 dB）几乎不改变任何指标 → **多余能量不在谐间**，
   而是「同一周期形状在周期之间对不上」＝幅度/相位的周间不稳定。

**已试的第一种修法**：`tools/phase_lock.py` 把谐波幅度的相位丢掉、按 n·f0(t) 积分重建（正弦建模重合成）。
cpp 2.09→3.21、flat4k -6.4→-9.7（梳变硬、高频噪降），但 hnr 19.0→13.0（重合成自身引入周间调制）。
数字互相矛盾，**只能靠耳朵裁决**——产物在 `out_zh/pl/`。

**耳朵裁决（2026-12-16）**：A 原样 > B 关噪声支 > D 相位锁定60 > C 相位锁定100 —— 三种后处理/削减全部是退步。
**后处理路线作废**（`tools/debuzz.py`、`tools/phase_lock.py` 只留作反例）。注意 C/D 的 cpp 升高、flat4k 下降，
听感却更差 → **cpp/hn 不能单独当验收标准，必须留人耳关口**。

**第二轮改引擎本身**（`tv_set_voc_tone()`，host 开关 `--harm-limit` / `--lifter`；默认值输出与 host.wav 逐字节相同）：
HARMONIC_LIMIT 0.47 是脉冲激励的频谱上限（≈11.3 kHz），lifter 的 `1/(1+i/tau)`（tau=4）是倒谱升余弦窗。
E=上限0.25、F=上限0.12、G=tau 2、H=tau 2+上限0.25；G/H 第一次把 hn_1_4 推到 +5.4/+6.2、hn_4_8 转正（+2.0/+2.6）。
这两处都是纯参数，不动模型权重，S3 上零额外开销——等耳朵选型后再固化进固件。

**第三轮（耳朵反馈：A 仍最好，E 接近 A，问「完全去掉背景噪音」）**
先量了 A 的“背景噪音”在哪：词间空隙本来就是数字静音（最安静 20.8% 帧 = −88 dB），
所以用户听到的是**压在有声段底下的非周期毛刺**，不是间隙噪声。B 更难听的原因是它把擦音和呼吸一起杀了。
于是加逐帧门：`tv_set_noise_voiced(gain)` + `tv_set_voiced_flag(voiced)`，用模型自己的
`pros[f*3+1] > 0`（host 对拍显示与 Python 参考 290 帧零翻转）只在有声帧压噪声支路，3 ms 一阶跟随防爆音；
host 开关 `--noise-voiced`。默认关闭时 `out_zh/v3/base.wav` 与 `host.wav` md5 全等 ✓。
P=有声段 0%、Q=35%、R=P+脉冲上限0.25 → hn_1_4 +5.0/+4.6/+4.8（A 是 +2.7），hn_4_8 首次接近 0。

**同时否证的一条**：`tools/pse.py`（时域周期平均做周期增强）。自检就不过——在完全定周期的 ref_g000 上
g=0 仍有 5.7% RMS 误差（周期估计差零点几个采样就会让高次谐波被梳状抵消），在 12% 滑音锚点上误差 41%，
说明它把滑音本身当成噪声削掉；hn_1_4 反而从 2.69 掉到 0.14。**声码器的“周期不整齐”不能用固定延迟梳去修**。

**教训（写死在这里）**：cpp/hn 与听感不一致已出现三次（C/D 升、PSE 降、E 与 A 接近），
客观指标只能用来排除方向，**不能当验收标准**，每轮必须出人耳试听。

**第四轮把问题重新定义成"机器尾音"**（耳朵原话：「还是A最像人，就是拖了一丢丢的机器尾音」）。
新建靶度量 `tools/tail_probe.py`：分开测"响帧"与其后"释放段"的 Welch 谱占比。
```
              2-5k 尾-身   5-11k 尾-身   谱心位移    释放时长
A(=g100)      +12.6       +22.7         +3440 Hz    0.33 s
golden(Py)    +12.9       +23.0         +3562 Hz    0.34 s   → 与 int8 移植无关
g000(关噪声支) +15.0       +23.8         +3176 Hz    0.37 s   → 尾音不来自噪声支，是谐波支
真人 F2        +6.4        +15.8         +1866 Hz    0.52 s   → 目标
真人 M2        +6.1        +18.8         +1684 Hz    0.47 s   → 目标
```
即：真人释放段本来也会变亮，这台声码器**超标约 6 dB / 谱心位移 2 倍**。目标不是剪掉尾巴，是削掉超出的几 dB。
`tools/tail_voicing.py` 又否掉一条捷径：A 的尾帧 64% 是 voiced、真人 66% —— **voicing 也分不开机器尾音与自然擦音**。

**两条修法与它们的结果**
- `tv_set_deringer(depth, fc, start_db, end_db)`：输出端电平门 + RBJ 二阶低通混合，纯时域、无 FFT、
  状态跨 block 存活（tile 无损铁律不破）。必须用**功率包络**门：第一版用 `|x|` 峰值跟随器完全没咬住
  （释放段 Crest Factor 高，RMS 掉 20 dB 时瞬时峰值只掉 8 dB）。
- `tv_set_harm_tilt(amount, ref_hz, lo_db, hi_db)`：只在谐波支的频率响应上乘一阶低通形状
  （噪声支不动 → 擦音嘶声理论上不受损），门控信号用模型自己的 harmonic mel 能量通道。
- 评估器 `tools/ring_eval.py`（尾区/擦音/正文三个口径的**绝对**能量差，避免 tail_probe 的占比口径被自身改动污染）。

**第五轮（耳朵裁决：W 优于 A，K 更闷）—— 指标第 4 次被耳朵推翻**
W（输出端去铃，depth 0.85 / fc 3k / 门 −10..−24 dB）数字最难看：尾区只削 −2.2 dB，擦音却 −4.9 dB，
我据此判定"不该赢"；K（谐波支倾斜）数字最好看（正文仅 −0.3 dB），一听就是"闷"。
→ **被听出来的不是"尾音高频占比超标"，而是二阶低通压掉了释放段的金属振铃**（尾音谱心位移 3440→2813 Hz）。
后续只能沿 W 这条轴（`--dering / --dering-fc / --dering-from / --dering-to`）用耳朵找"更干净"与"发闷"的分界线，
K 路线作废（`tv_set_harm_tilt` 保留但默认关闭，其门开度统计 `tv_harm_tilt_stats` 留作模型侧证据）。
W 已用新代码逐指标复刻成功（与 `out_zh/ring/W_d85.wav` 全部指标相同），该轴可精确微调。
零回归：所有开关默认 0 时输出与 `host.wav` md5 全等（v3/v4/v5/v7/v8 各验一次）。

**第五轮的最终裁决（2026-12-16）**：把 A 和 W 放在一起重听 →「**还是A好，W原来是变闷了**」。
也就是说上一次"W 比 A 好"是**没有锚点时的误判**：单独听 W 时尾巴少了，会觉得干净；
和 A 直接对切就发现那是损失了亮度和细节。**所有"削高频"的后处理路线到此全部关闭**
（相位锁定 C/D、关噪声支 B、有声帧压噪声 P/Q/R、谐波支倾斜 K、输出端去铃 W 系列）。
基线未受影响：引擎默认参数输出与 `out_zh/host.wav` md5 逐字节相同。
剩下的唯一可能性是"尾巴的高频**性质**不对（过于周期）而非**数量**不对"，
用 `tools/tail_harmonic.py`（逐帧梳状 on/off 能量比，4-11 kHz，分尾区与正文）对照真人录音验证；
若 A 的尾区确实比真人更周期，可做的操作是**把周期性高频换成同等能量的非周期性高频**（保能量、不减亮度），
而不是继续衰减。
**注意（自纠）**：该脚本第一版把 scipy `stft()` 返回的秒制时间轴又乘了一次 hop（`th=(tt+0.5)*hop/sr`），
导致真人文件的 voiced 帧只剩开头几十毫秒、comb/noise 数字不可用；已改为 `th = tt` 重跑。
教训：任何"逐帧对齐两套时间栅格"的代码，必须先打印 `n / t[0]..t[-1]` 自检再信结果
（`tools/th_diag.py` 就是为此而写的探针）。

**修正后的尾音周期度实测（`out_zh/tail_harmonic.txt`）** —— 第二个假设也不成立：
```
                尾区 comb/noise   正文 comb/noise   尾-正文   尾区 4-11k 能量(相对正文)
A (g100)             −8.0 dB          −10.8 dB      +2.8 dB          −0.6 dB
golden (Python)      −9.3 dB          −10.9 dB      +1.5 dB          −0.9 dB
真人 F2              −9.6 dB (12帧)   −10.2 dB      +0.6 dB          −5.8 dB
真人 M2              −9.0 dB (仅1帧，不可用)
```
读法：A 的尾音并非"过分的周期振铃"（−8 dB 表示 4-11 kHz 仍以噪声状成分为主），
与真人的周期度差只有 **2.2 dB**，且 9 帧样本、噪声很大；
真正稳定的差别仍是**能量**：A 的尾区高频比正文只低 0.6 dB，真人低 5.8 dB。
而"削能量"这件事已经在耳朵上被判为发闷。→ **结论定死：尾音偏亮是模型侧（预测谱在释放帧不衰减高频）
的特性，输出端后处理无法在不牺牲亮度/清晰度的前提下修掉。A 即最终音质基线。**
要改只能改模型（训练数据侧/释放帧的高频能量），属另一条工程线。

## 无 PSRAM（ESP32-S3FN8）内存压缩：第一刀 −151,478 B，逐字节无损

用户提问「加个闪存卡不就有 PSRAM 了」→ 不行：PSRAM 是 cache 映射进地址空间的随机存取内存，
闪存（SD/NOR）是块设备（按扇区读写、写前擦除），不能承载累加器/查找表/tile 缓冲，且随机读慢两个数量级。
**权重 4.61 MB 本来就在闪存里**（分区 4,849,664 B），缺的是 **35 KB 内存**，不是存储。

两处改动（`engine/tv.c`、`engine/tv.h`），都不改一个比特输出，host 端 md5 == `11f6cb408bdec346047a1bda1f4dd022`：

| 项 | 原 | 现 | 做法 |
|---|---|---|---|
| softmax 表 | 101,639 B（11 个 block 各一份 malloc） | 13,673 B（**一份共享 scratch**，`block_forward` 开头按该 block 的 `exp(-score_scale)` 递推重建） | 同一个 block 的 attention 跑完才会进下一个 block，两核只读同一份，无竞争 |
| bias | 71,960 B（48 个 linear 的 float 副本） | 8,448 B（只有 `project` 需要私有副本，因为它折进了 +128 常数） | `lin->bias` 直接指向容器（设备上即 flash mmap）；`free_linear` 用 `bias != b` 判是否该 free |
| 合计常驻 | 279,455 B | **127,977 B** | |

顺带修了 `tools/mem_model.py` 两处：预算表原来算 `avail - tile` 却拿它跟 resident 比（口径错），
现在按 `avail − resident − tile` 报真实余量与可支持的语音时长；softmax LUT 口径改为「最长那张表」。
当前（resident 127,977）对 244,616 B 内 RAM：tile=8 余 27,039 B（0.38 s），tile=4 余 69,535 B（0.97 s）。

**还剩最后一刀**：固件侧 `tv_kernels_s3.c` 从 flash 数据推导的 `scale` 72,064 B 与 `raw_pre`/`pre` 33,792 B
（合计 105,856 B）。砍掉后 resident ≈ 22 KB，tile=8 能支持约 1.8 s、tile=4 约 2.8 s。
代价是热循环里 `scale` 要用 `in_scale * ws[n]` 现算、preload 要现打包，需在真板上量 RTF 是否还够。

