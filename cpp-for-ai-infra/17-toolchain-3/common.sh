# run <命令...>：先打印命令，再打印它的输出（stdout 和 stderr），最后一行是非零的退出码
set -euo pipefail
run() {
  echo "\$ $*"
  local rc=0
  "$@" 2>&1 || rc=$?
  if [ $rc != 0 ]; then echo "[exit code $rc]"; fi
  echo
}
