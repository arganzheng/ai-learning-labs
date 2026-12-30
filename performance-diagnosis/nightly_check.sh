#!/usr/bin/env bash
# https://arganzheng.life/performance-regressions-bisection-and-prevention.html
nums() { jq -r .request_throughput "$1"/*.json | paste -sd, -; }
status=0
for pair in previous:0.03 baseline:0.05; do      # 和谁比 : 门槛
  ref=${pair%:*}
  out=$(python3 compare.py "$(nums results/$ref)" "$(nums results/today)" "${pair#*:}"); rc=$?
  echo "$ref: $out"
  if [ $rc -ne 0 ]; then status=1; fi          # 退化或分不出来，都要有人看
done
exit $status
