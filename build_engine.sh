#!/bin/bash
# Builds the path tracer (lume/build/liblume.so) and the cloud renderer used for the sky.
# Needs: g++, ispc, Embree 4, Open Image Denoise 2. `conda env create -f environment.yml` brings all of them.
# Other places: PREFIX=/path/with/include/and/lib ISPC=/path/to/ispc ./build_engine.sh
set -e
cd "$(dirname "$0")"
PREFIX="${PREFIX:-$CONDA_PREFIX}"; ISPC="${ISPC:-ispc}"; CXX="${CXX:-g++}"; PY="${PYTHON:-python3}"
[ -n "$PREFIX" ] || { echo "activate the conda environment first, or set PREFIX"; exit 1; }
# the kernel always runs 16 paths at a time; pick the widest instructions this processor has
if [ -z "$TARGET" ]; then
  if   grep -qw avx512_fp16 /proc/cpuinfo 2>/dev/null; then TARGET=avx512spr-x16
  elif grep -qw avx512vl    /proc/cpuinfo 2>/dev/null; then TARGET=avx512skx-x16
  else TARGET=avx2-i32x16; fi
fi
echo "building for $TARGET"
mkdir -p lume/build; FLAGS="-O3 --opt=fast-math --math-lib=fast --target=$TARGET --pic --woff"
"$PY" lume/src/prep.py lume/src/lume.ispc lume/build/lume_gen.ispc
"$ISPC" $FLAGS -I "$PREFIX/include" -I lume/src lume/build/lume_gen.ispc -o lume/build/lume.o -h lume/build/lume_ispc.h
"$CXX" -w -std=c++17 -O3 -march=native -fPIC -shared lume/src/host.cpp lume/build/lume.o -I "$PREFIX/include" -I lume/src -L "$PREFIX/lib" -lembree4 -lOpenImageDenoise -lpthread -Wl,-rpath,"$PREFIX/lib" -o lume/build/liblume.so
"$PY" lume/src/prep.py parts/sky/cloud.ispc lume/build/cloud_gen.ispc
"$ISPC" $FLAGS lume/build/cloud_gen.ispc -o lume/build/cloud.o
"$CXX" -shared -o parts/sky/libcloud.so lume/build/cloud.o -lm
echo "done: lume/build/liblume.so"
