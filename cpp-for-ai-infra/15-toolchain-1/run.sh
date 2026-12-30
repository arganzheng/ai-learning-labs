#!/usr/bin/env bash
# 依次运行每个小节的例子，全部输出留在 build/*.txt。需要 cmake、ninja、ccache、clangd；torch 那一组需要 pip install torch==2.14.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for part in ${*:-find-torch options incremental compile-db versions}; do
  echo "######## $part"
  bash "$part/run.sh" 2>&1 | sed -u "s|$PWD/||g; s|$(dirname "$PWD")/||g; s|$HOME|~|g; s|../common.sh: line 3: *[0-9]* ||" | tee "build/$part.txt"
done

# 每一行：哪一组、输出里必须有的一段文字
if [ $# = 0 ]; then
  missing=0
  while IFS=$'\t' read -r part text; do
    grep -qF -- "$text" "build/$part.txt" || { echo "MISSING in $part: $text"; missing=1; }
  done < expect.txt
  exit $missing
fi
