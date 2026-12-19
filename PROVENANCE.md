# Provenance

## Code

This repository is a port of **[ngxson/tiny-voca-esp32s3](https://github.com/ngxson/tiny-voca-esp32s3)**,
Apache-2.0, taken at upstream commit:

```
272c24d  Prebuilt firmware and model on Hugging Face; clone and flash directly
```

The port lives on a single squashed initial commit (the incremental history against
upstream is kept locally on the `port-history` branch; it cannot be published here because
the objects belong to the upstream repository, not to this one). What changed relative to
upstream, in the order it was done:

1. `chore` — build output ignored (`*.exe`, `out*/`, `*.wav`) on top of the upstream gitignore.
2. `feat(engine)` — **one shared softmax LUT** (11 per-block tables, 101,639 B, refilled per
   block visit with the identical double recurrence) and **flash-aliased linear biases**
   (71,960 B no longer copied into RAM; only `project`, which folds the GELU clamp constant
   into its bias, keeps a private copy). Resident: 279,455 B → 127,977 B, host output
   bit-identical.
3. `feat(firmware)` — **run the model without PSRAM**: int4 scale tables and repacked row
   prefixes (105,856 B) recomputed into 16-element stack temporaries per block instead of
   prepared at load; `TV_TILE` and `VOC_BLOCK` become board defaults (cardputer: 4 / 1024,
   both byte-identical to the 64 / 8192 baseline on the host); the load gate asks the largest
   internal block instead of whether PSRAM exists; `mmbench` declines instead of panicking
   where there is no PSRAM to benchmark against.
4. `fix(zh)` — **make a typed Chinese phrase actually reach the synthesizer**: the sentence
   splitter only counted ASCII alnum as content (every Chinese-only utterance was dropped in
   silence); `frame_budget()` subtracted its fixed cost from free PSRAM, which is negative
   without PSRAM, so it returned a budget of zero frames; `tv_vocoder_stream` allocated two
   branches and a block buffer without checking, turning an allocation failure into a
   `StoreProhibited` panic mid-sentence. It now allocates through `tv_alloc` (so the no-PSRAM
   arena serves them), checks every pointer and returns `TV_OOM` instead of writing through NULL.
   Also carries the lookup-table Mandarin front end
   (`firmware/main/phonemize_zh.c`, 10,385 words) and the tools that built and accepted it.
5. `docs` — `PORTING-ZH.md`, the porting log for the Chinese voice and the no-PSRAM memory work.

`third_party/dizione` is unchanged from [audio.cpp](https://github.com/0xShug0/audio.cpp)
(Apache-2.0); see `third_party/dizione/PROVENANCE.md`.

## Acceptance evidence

Every claim above was measured, not estimated:

| claim | how it was checked |
| --- | --- |
| memory cuts do not change audio | host build md5 `11f6cb408bdec346047a1bda1f4dd022`, unchanged across all engine and `TV_TILE` / `VOC_BLOCK` variants (`cmp` byte-identical) |
| model loads with no PSRAM | `model ready in 121.7 ms; internal free 212820 (largest 200704), PSRAM 0` on an ESP32-S3FN8 |
| Chinese reaches the synthesizer | `你好。` → `9 phonemes, 53 frames, 0.57 s audio`, no crash |
| front end correctness | 99.97 % phoneme agreement with the Python gold over a 10,696-sentence corpus (`tools/zh_accept.py`) |

## Model weights — cleared (provenance audit, 2026-12-17)

Every link in the chain was checked against its authoritative source on 2026-12-17 (license
fields read from the upstream repos and model cards directly, not from secondary sources):

| link | what it is | license (verified) | role here | shipped in this repo |
| --- | --- | --- | --- | --- |
| [ngxson/tiny-voca-esp32s3](https://github.com/ngxson/tiny-voca-esp32s3) @`272c24d` | the port this repo forks | Apache-2.0 | firmware/engine base | code, attributed above |
| [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca) | the model family | Apache-2.0 code **and weights**; its English dataset CC BY 4.0 | architecture | no weights, no dataset |
| [ValueMoonLab/qora-voca-zh](https://github.com/ValueMoonLab/qora-voca-zh) | the Mandarin model, trained **from scratch** (no pretrained weights are ever loaded) | Apache-2.0 + NOTICE; public releases carry the checkpoint | produces `tvoca.bin` | no weights here; they live there |
| [Qwen3-TTS 1.7B-Base / VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | teacher that **generated all training audio** (25.25 h, synthetic, three text-designed voices — no real person cloned; corpus is original template sentences + public-domain poetry). Audio was produced locally from the open Apache-2.0 weights, not through any hosted demo, so no demo-only terms are in play; Apache-2.0 places no restrictions on model output | Apache-2.0 (HF model card) | training data only | not included, not needed |
| [lyonlu13/wav2vec2-large-zh-singing-phoneme-ctc](https://huggingface.co/lyonlu13/wav2vec2-large-zh-singing-phoneme-ctc) | **offline annotation tool** (forced alignment). Its declared upstream layers are both Apache-2.0: [jonatasgrosman/…-chinese-zh-cn](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn) and [facebook/wav2vec2-large-xlsr-53](https://huggingface.co/facebook/wav2vec2-large-xlsr-53) | leaf card states no license; bases Apache-2.0 | labels our own synthetic audio; never on-device | not included, not needed for inference |
| [pypinyin](https://github.com/mozillazg/python-pinyin) (+ [phrase-pinyin-data](https://github.com/mozillazg/phrase-pinyin-data), [pinyin-data](https://github.com/mozillazg/pinyin-data)) | pronunciation dictionaries behind the zh front end | MIT (pypinyin bundles the default `pinyin.txt`-lineage phrase set; CC-CEDICT-derived data only enters through the optional `pypinyin_dict` add-on, which `tools/build_zh_front.py` does not import — it uses the default `pinyin_dict`/`phrases_dict` only) | generates the `zh.words`/`zh.chars` tables at build time | tables are build artifacts, not committed |
| [jieba](https://github.com/fxsjy/jieba) | word-frequency list sliced into the `zh.seg` table | MIT (including its `dict.txt`) | `tools/build_zh_front.py` `SEG_DICT`, top-frequency slice | table is a build artifact, not committed |
| dizione via [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) | English phonemizer, vendored unchanged | Apache-2.0 | `third_party/dizione` (its own LICENSE retained) | source, attributed |

The full training-data documentation (corpus composition, QC gates, voice designs, seeds,
reproduction commands) is in `qora-voca-zh`: `docs/dataset-card.md` and `docs/model-card.md`.

**Verdict.** The Mandarin weights are original work of ValueMoonLab, Apache-2.0, and free to
redistribute. Anyone redistributing the built containers (`tvoca.bin`, the phonemizer table)
must ship this repo's `NOTICE` (attribution for the MIT dictionaries and the Apache chain) and
keep `LICENSE` + `NOTICE` intact per Apache-2.0 §4. The aligner weights themselves stay in the
offline annotation environment and are never bundled.

