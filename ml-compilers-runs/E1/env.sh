TRITON_PYTHON=${TRITON_PYTHON:-/home/ubuntu/venvs/triton/bin/python}
export TRITON_PTXAS_PATH="$PWD/../C1/ptxas"
export TRITON_ALWAYS_COMPILE=1
export PYTHONDONTWRITEBYTECODE=1

compress_dump() {
  if (( $(wc -c < "$1") > 5000000 )); then
    gzip -n -f "$1"
  else
    rm -f "$1.gz"
  fi
}
