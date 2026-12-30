#!/usr/bin/env bash
# 依次运行每个小节的例子，输出留在 build/*.txt。需要 cmake、clang-format、clang-tidy
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for part in ${*:-gtest tidy mutation}; do
  echo "######## $part"
  bash "$part/run.sh" 2>&1 | sed -u "s|$PWD/||g; s|$(dirname "$PWD")/||g; s|$HOME|~|g; s|../common.sh: line 3: *[0-9]* ||" | tee "build/$part.txt"
done
