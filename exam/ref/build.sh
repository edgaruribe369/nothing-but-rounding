#!/bin/sh
# Compiles the quantizer of llama.cpp alone, twice: without and with fused multiply-add. Only for making honest test files; the tool doesn't need it.
set -e
cd "$(dirname "$0")"; C=868803eb50d0c014f8c68a6ab94a877e90920416
[ -d llama.cpp ] || { git init -q llama.cpp; git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $C; git -C llama.cpp checkout -q FETCH_HEAD; }
for m in off on; do cc -O3 -ffp-contract=$m -fPIC -shared -Illama.cpp/ggml/include -Illama.cpp/ggml/src -Illama.cpp/ggml/src/ggml-cpu llama.cpp/ggml/src/ggml-quants.c stub.c -lm -o libq_$m.dylib; done
