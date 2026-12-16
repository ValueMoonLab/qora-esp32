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
   without PSRAM, so it returned a budget of zero frames; `tv_vocoder_stream` malloc'd two
   branches and a block buffer without checking, turning an allocation failure into a
   `StoreProhibited` panic mid-sentence. Also carries the lookup-table Mandarin front end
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

## Model weights — **open question, do not treat as cleared**

The English base model comes from [tiny-voca](https://github.com/n4ze3m/tiny-voca),
declared Apache-2.0 by its authors. **The Mandarin voice weights referenced by
`PORTING-ZH.md` are not published in this repository, and their training-data and teacher
provenance has not yet been documented and verified.** Until that is done, code in this
repository is Apache-2.0 but no claim is made that the Chinese weights are free for
redistribution or commercial use. Track it in `PORTING-ZH.md`.
