# Host build of the engine (reference kernels, QACC emulation) for validation against the golden model.
#
# POSIX (Linux/macOS): `make CC=gcc` builds ./tvhost.
# Windows (MinGW): `mingw32-make CC=gcc` builds tvhost.exe (OS=Windows_NT selects the shim branch).
# On Windows the clean rule needs `mingw32-make RM=del` (`rm` does not exist in cmd).

CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter

SRCS = main.c ../tv.c ../tv_dsp.c ../tv_kernels_ref.c

ifeq ($(OS),Windows_NT)
EXE = .exe
SRCS += clock_shim.c
# Force-include the shim: -std=c11 hides M_PI/M_SQRT1_2/posix_memalign, and it maps heap_caps_*.
override CFLAGS += -include mingw_shim.h
else
# glibc only exposes M_PI, M_SQRT1_2 and posix_memalign with _DEFAULT_SOURCE under -std=c11
# (macOS defines them regardless; harmless there).
override CFLAGS += -D_DEFAULT_SOURCE
endif

TARGET = tvhost$(EXE)

$(TARGET): $(SRCS) ../tv.h ../tv_kernels.h
	$(CC) $(CFLAGS) -o $@ $(SRCS) -lm

clean:
	-$(RM) $(TARGET)
