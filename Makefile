# Inexorabilis 1 - a UCI chess engine written in C17
# Copyright (c) 2026 BH12963
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

CC          := gcc
WIN_CC      := $(shell command -v x86_64-w64-mingw32-gcc-posix 2>/dev/null || echo x86_64-w64-mingw32-gcc)
SRC         := Inexorabilis.c
NET         := net.bin
EXE         := Inexorabilis

CFLAGS_COMMON := -std=c17 -Wall -Wextra -Wshadow -Wformat=2 -pthread -DNET_FILE='"$(NET)"'
LDFLAGS       := -pthread -lm
WIN_LDFLAGS   := -static -Wl,-Bstatic -lpthread -Wl,-Bdynamic -lm

.PHONY: all release portable avx2 popcnt linux win-avx2 win-popcnt win dist debug bench clean

all: release

release: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -march=native -flto=auto -s $(SRC) -o $(EXE) $(LDFLAGS)

portable: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -s $(SRC) -o $(EXE) $(LDFLAGS)

avx2: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v3 -flto=auto -s $(SRC) -o $(EXE)-avx2 $(LDFLAGS)

popcnt: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v2 -flto=auto -s $(SRC) -o $(EXE)-popcnt $(LDFLAGS)

linux: release avx2 popcnt

win-avx2: $(SRC) $(NET)
	$(WIN_CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v3 -flto=auto -s $(SRC) -o $(EXE)-avx2.exe $(WIN_LDFLAGS)

win-popcnt: $(SRC) $(NET)
	$(WIN_CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v2 -flto=auto -s $(SRC) -o $(EXE)-popcnt.exe $(WIN_LDFLAGS)

win: win-avx2 win-popcnt

dist: linux win

debug: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined $(SRC) -o $(EXE) $(LDFLAGS)

bench: release
	./$(EXE) bench

clean:
	rm -f $(EXE) $(EXE).exe $(EXE)-avx2 $(EXE)-avx2.exe $(EXE)-popcnt $(EXE)-popcnt.exe
