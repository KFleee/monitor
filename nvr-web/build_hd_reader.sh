#!/bin/sh
set -eu
cd "$(dirname "$0")"
prefix="${FFMPEG_PREFIX:-/opt/homebrew/opt/ffmpeg}"
cc -O2 -Wall -Wextra -I"$prefix/include" -L"$prefix/lib" hd_reader.c \
    -lavformat -lavcodec -lavutil -o .hd_reader.tmp
mv .hd_reader.tmp .hd_reader
