# Host build of the engine (reference kernels, QACC emulation) for validation against the golden model.
#
# POSIX (Linux/macOS): `make CC=gcc` builds ./tvhost.
# Windows (MinGW): `mingw32-make CC=gcc` builds tvhost.exe (OS=Windows_NT selects the shim branch).
# On Windows the clean rule needs `mingw32-make RM=del` (`rm` does not exist in cmd).
#
# `make faulttest` runs the WO4/WO5 fault-injection, long-input and console-input suites;
# the engine tests need the three exported out_zh/ files (exits 2 when they are missing),
# inputtest needs no data files.

CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter
# tv.c builds tensor names like "encoder.blocks.3.attention.qkv" (~35 B) in 96-byte buffers.
# GCC cannot bound the caller-supplied prefix and so flags snprintf as possibly truncated;
# the names are far shorter, so silence that false positive (and clang's unknown-option note).
CFLAGS += -Wno-format-truncation -Wno-unknown-warning-option

ENGINE = ../tv.c ../tv_dsp.c ../tv_kernels_ref.c

ifeq ($(OS),Windows_NT)
EXE = .exe
CLOCK = clock_shim.c
# Force-include the shim: -std=c11 hides M_PI/M_SQRT1_2/posix_memalign, and it maps heap_caps_*.
override CFLAGS += -include mingw_shim.h
else
EXE =
CLOCK =
# glibc only exposes M_PI, M_SQRT1_2 and posix_memalign with _DEFAULT_SOURCE under -std=c11
# (macOS defines them regardless; harmless there).
override CFLAGS += -D_DEFAULT_SOURCE
endif

TARGET = tvhost$(EXE)

$(TARGET): main.c $(ENGINE) $(CLOCK) ../tv.h ../tv_kernels.h
	$(CC) $(CFLAGS) -o $@ main.c $(ENGINE) $(CLOCK) -lm

# ---------------------------------------------------------------------------
# WO4 tests.  None of these touch the production sources: the engine objects are
# recompiled with macros that route their heap calls to wrappers defined here.

# A. oomtest: the N-th allocation fails, the API must error cleanly and leak nothing.
#    tv.c/tv_dsp.c see t_malloc/t_calloc/t_free (and tv_alloc/tv_free from oomtest.c);
#    tv_kernels_ref.c exports ref_tv_alloc/ref_tv_free so oomtest.c owns the real names.
OOMTEST = oomtest$(EXE)
OOM_OBJS = oomtest.o oom_tv.o oom_dsp.o oom_kernels.o

$(OOMTEST): $(OOM_OBJS) $(CLOCK) ../tv.h ../tv_kernels.h
	$(CC) $(CFLAGS) -o $@ $(OOM_OBJS) $(CLOCK) -lm

oomtest.o: oomtest.c oom_shim.h ../tv.h ../tv_kernels.h
	$(CC) $(CFLAGS) -I.. -c -o $@ oomtest.c

oom_tv.o: ../tv.c ../tv.h ../tv_kernels.h oom_shim.h
	$(CC) -include oom_shim.h $(CFLAGS) -Dmalloc=t_malloc -Dcalloc=t_calloc -Dfree=t_free \
	    -c -o $@ ../tv.c

oom_dsp.o: ../tv_dsp.c ../tv.h ../tv_kernels.h oom_shim.h
	$(CC) -include oom_shim.h $(CFLAGS) -Dmalloc=t_malloc -Dcalloc=t_calloc -Dfree=t_free \
	    -c -o $@ ../tv_dsp.c

# Only the engine-private allocator is renamed here: ref_tv_alloc() calls libc malloc itself,
# so redirecting malloc in this file would recurse.
oom_kernels.o: ../tv_kernels_ref.c ../tv_kernels.h oom_shim.h
	$(CC) $(CFLAGS) -Dtv_alloc=ref_tv_alloc -Dtv_free=ref_tv_free -c -o $@ ../tv_kernels_ref.c

# B. longtest: 1024 codepoints accepted, 1025/2000 rejected with "too long".
LONGTEST = longtest$(EXE)
# zh_tn.c/h and its generated table inc must be listed so the longtest link also builds
# zh_tn.o; only the .c sources go on the compile line (the .inc is #included, not compiled).
PHONEMIZE_ZH = ../../firmware/main/phonemize_zh.c ../../firmware/main/zh_tn.c \
               ../../firmware/main/zh_tn.h ../../firmware/main/zh_tn_tables.inc

$(LONGTEST): longtest.c $(PHONEMIZE_ZH) $(ENGINE) $(CLOCK) ../../firmware/main/phonemize.h ../tv.h
	$(CC) $(CFLAGS) -I.. -I../../firmware/main -o $@ longtest.c $(filter %.c,$(PHONEMIZE_ZH)) $(ENGINE) $(CLOCK) -lm

# D. inputtest: the portable console input unit in firmware/main/line_input.c.
INPUTTEST = inputtest$(EXE)

$(INPUTTEST): inputtest.c ../../firmware/main/line_input.c ../../firmware/main/line_input.h
	$(CC) $(CFLAGS) -I../../firmware/main -o $@ inputtest.c ../../firmware/main/line_input.c

# C. i2stest: drives firmware/drivers/i2s_player.c error paths through the stubbed drivers.
I2STEST = i2stest$(EXE)
I2S_STUBS = stubs/driver/i2s_std.h stubs/freertos/FreeRTOS.h stubs/freertos/queue.h stubs/freertos/task.h

$(I2STEST): i2stest.c ../../firmware/drivers/i2s_player.c ../../firmware/drivers/i2s_player.h $(I2S_STUBS) ../tv_kernels.h
	$(CC) $(CFLAGS) -I.. -I../../firmware/drivers -Istubs -o $@ i2stest.c ../../firmware/drivers/i2s_player.c -lm

# E. tntest: the device text normaliser (firmware/main/zh_tn.c) against engine/host/tn_vectors.tsv.
TNTEST = tntest$(EXE)
ZH_TN = ../../firmware/main/zh_tn.c ../../firmware/main/zh_tn.h ../../firmware/main/zh_tn_tables.inc

$(TNTEST): tntest.c $(ZH_TN)
	$(CC) $(CFLAGS) -I../../firmware/main -o $@ tntest.c ../../firmware/main/zh_tn.c

# Everything at once, from the repo root, against the exported Chinese model.
# inputtest needs no data files.
ZH = ../../out_zh

# Recipe paths: cmd.exe does not execute forward-slash executable paths.
ifeq ($(OS),Windows_NT)
HOST = engine\host
OUT = out_zh
FAULT_SEP = $(subst x,\,x)
else
HOST = engine/host
OUT = out_zh
FAULT_SEP = /
endif

ifeq ($(wildcard $(ZH)/tvoca.bin $(ZH)/test0.bin $(ZH)/phonemizer_zh.bin),)
faulttest: oomtest longtest i2stest inputtest
	@echo "faulttest: missing out_zh files (need out_zh/tvoca.bin, out_zh/test0.bin, out_zh/phonemizer_zh.bin)"
	@exit 2
else
faulttest: oomtest longtest i2stest inputtest
	cd ..$(FAULT_SEP).. && $(HOST)$(FAULT_SEP)oomtest$(EXE) $(OUT)$(FAULT_SEP)tvoca.bin $(OUT)$(FAULT_SEP)test0.bin
	cd ..$(FAULT_SEP).. && $(HOST)$(FAULT_SEP)longtest$(EXE) $(OUT)$(FAULT_SEP)phonemizer_zh.bin
	cd ..$(FAULT_SEP).. && $(HOST)$(FAULT_SEP)i2stest$(EXE)
	cd ..$(FAULT_SEP).. && $(HOST)$(FAULT_SEP)inputtest$(EXE)
endif

ifeq ($(OS),Windows_NT)
# Accept `mingw32-make oomtest` as well as the .exe name; on POSIX the target is the binary.
.PHONY: oomtest longtest i2stest inputtest tntest
oomtest: oomtest$(EXE)
longtest: longtest$(EXE)
i2stest: i2stest$(EXE)
inputtest: inputtest$(EXE)
tntest: tntest$(EXE)
endif

.PHONY: faulttest

clean:
	-$(RM) $(TARGET) $(OOMTEST) longtest$(EXE) i2stest$(EXE) inputtest$(EXE) tntest$(EXE)
	-$(RM) $(OOM_OBJS)
