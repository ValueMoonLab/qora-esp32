// Phase-aware memory budget for the PSRAM-less cardputer, shared by firmware/main/main.c
// (frame_budget() + the tokens_fit gate), engine/host/zhsay.c and engine/host/arenatest.c so
// the host models and the device gate can never drift apart.
//
// tv_synthesize runs three sequential phases with different live sets, so one reserve-everything
// ceiling at entry is wrong (it would cap a chunk at ~4 chars). The gates below reserve only what
// is actually alive at each phase's peak, plus TV_STREAM_SLOP for the player-owned stream chunks
// that outlive the piece (backpressure caps them at 2 in flight; i2s_player_drain() at say_piece
// entry gives them back before the next budget is computed):
//
//   predict phase: ~5150 B/token live at once (x freed before h1/h2, measured slope peak.c);
//                  no frame array exists yet, only the in-flight stream chunks compete.
//   stack phase:   tile scratch TV_TILE_BYTES (freed before the vocoder) + ~2304 B/frame.
//   vocoder phase: tile already freed; ph T*768 + voc arrays ~T*1125 + branch x2 61,560
//                  + out block 4,096 + the filling stream chunk 9,664 = 75,320 fixed
//                  + 1,893 B/frame.
//
// A piece passes when n fits the predict envelope AND the predicted T fits BOTH the stack
// and the vocoder envelope. tv.c checks the real predicted T against opt.max_frames after
// predict and returns TV_TOO_LONG, which main.c answers by splitting the text and recursing.
// Single chars are <= 36 frames and <= ~8 tokens: on a drained 180,176 B arena run both gates
// always pass (36 frames: max(47,104+82,944, 75,320+68,148)+24,576 = 168,044 <= 180,176),
// so the recursive split can never drop a character. That is the zero-drop axiom.
#ifndef TV_BUDGET_H
#define TV_BUDGET_H

// PSRAM board measured coefficients for frame_budget(): the fixed reserve, the largest-block
// reserve, the two per-frame costs and the model's frame ceiling. Values are from the existing
// board measurements; naming them keeps main.c and the report in sync without changing behaviour.
#define TV_PSRAM_RESERVED_BYTES   (1200 * 1024)
#define TV_PSRAM_LARGEST_RESERVE  (64 * 1024)
#define TV_PSRAM_FRAME_BYTES      2900
#define TV_PSRAM_FRAME_LARGEST    800
#define TV_PSRAM_MAX_FRAMES       3000

// Tile scratch bytes by TV_TILE (tools/mem_model.py, fixed(T)); TV_TILE is a compile definition
// (CMakeLists.txt, engine/tv.c defaults to 64).
#ifndef TV_TILE
#define TV_TILE 64
#endif
#if TV_TILE >= 64
#define TV_TILE_BYTES 684544
#elif TV_TILE >= 16
#define TV_TILE_BYTES 174592
#elif TV_TILE >= 8
#define TV_TILE_BYTES 89600
#else
#define TV_TILE_BYTES 47104
#endif

#define TV_FRAME_RAM 2304      // decode stacks: frames+ph+scratch per frame (peak.c)
#define TV_TOKEN_RAM 5150      // predict_durations per token, x freed early (peak.c slope)
#define TV_VOC_FIXED 75320     // branch x2 (30,780 each) + out block 4,096 + filling chunk 9,664
#define TV_VOC_RAM   1893      // vocoder phase per frame: ph 768 + voc arrays ~1125
#define TV_STREAM_SLOP 24576   // 2 in-flight 9,664 B player chunks + alignment/headroom; the
                               // arena now comes from largest-16384 (~196 KB run), which funds
                               // the observed worst single char (42 frames: 稻香的享/香/》).
                               // A rare ARENA MISS is survivable (tv_alloc falls back to the
                               // general heap; measured, it recovered); a dropped char is not.

// Does a predicted frame count T fit both phase envelopes in `run` free bytes?
static inline int tv_budget_frame_fit(long run, long T) {
    long stack = TV_TILE_BYTES + T * TV_FRAME_RAM;
    long voc = TV_VOC_FIXED + T * TV_VOC_RAM;
    long peak = stack > voc ? stack : voc;
    return peak + TV_STREAM_SLOP <= run;
}

// Does an n-token piece fit the predict envelope in `run` free bytes?
static inline int tv_budget_token_fit(long run, long n) {
    return n * TV_TOKEN_RAM + TV_STREAM_SLOP <= run;
}

// Largest T that fits both envelopes (0 when nothing fits): the opt.max_frames gate.
static inline long tv_budget_frames(long run) {
    long f1 = (run - TV_TILE_BYTES - TV_STREAM_SLOP) / TV_FRAME_RAM;
    long f2 = (run - TV_VOC_FIXED - TV_STREAM_SLOP) / TV_VOC_RAM;
    long f = f1 < f2 ? f1 : f2;
    return f > 0 ? f : 0;
}

// Largest n that fits the predict envelope (0 when nothing fits): the tokens_fit gate.
static inline long tv_budget_tokens(long run) {
    long t = (run - TV_STREAM_SLOP) / TV_TOKEN_RAM;
    return t > 0 ? t : 0;
}

// Recursive-split guards (main.c say_piece / zhsay.c): runaway guards only, never content
// limits. Every split partitions the text and every leaf consumes at least one codepoint, so
// a say() of `len` bytes makes at most 2*len-1 piece calls (leaves <= codepoints <= len, and
// internal nodes <= leaves-1 since every split has >= 2 children). This cap therefore can
// never fire on well-formed splits: the zero-drop axiom holds for whole paragraphs, not just
// single chars. A fixed cap (the old 64) dropped the tail of long paragraphs at 42 frames.
static inline int tv_split_piece_cap(long len) {
    return (int)(2 * len + 16);
}
// Halving reaches a single codepoint in ceil(log2(c)) steps, +1 for the clause split at depth
// 0. 16 covers 32,768-codepoint sentences, far beyond the console's 2 KB say buffer (<= 2046
// codepoints -> leaf depth <= 12). tv_split_hard already refuses single codepoints, so the
// recursion terminates on its own; the cap only catches a broken splitter.
#define TV_SPLIT_DEPTH_CAP 16

#endif
