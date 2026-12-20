#!/bin/sh
set -eu
cd "$(dirname "$0")"
clang++ --target=wasm32 -std=c++20 -O3 -msimd128 -ffreestanding -fno-builtin -fno-exceptions -fno-rtti -nostdlib engine.cpp -Wl,--no-entry -Wl,--export-all -Wl,--export-memory -Wl,-z,stack-size=2097152 -Wl,--initial-memory=67108864 -Wl,--max-memory=134217728 -o engine.wasm
