#!/bin/bash
# https://arganzheng.life/hangs-and-intermittent-stalls.html
OUT=/shared/diag/$1/$(hostname); mkdir -p $OUT; exec 2>$OUT/errors.txt
PIDS=$(pgrep -f "$2" | grep -vx $$)                    # 例如 train.py；去掉这个脚本自己
stacks() { for p in $PIDS; do timeout 20 py-spy dump --nonblocking --pid $p > $OUT/$1.$p.txt & done; wait; }

date +%s.%N > $OUT/time.txt; chronyc tracking >> $OUT/time.txt
stacks py1
ps -eLo pid,tid,stat,wchan:32,pcpu,lstart,comm > $OUT/threads.txt     # wchan：在内核里等什么
for p in $PIDS; do tr '\0' '\n' < /proc/$p/environ | grep -E '^(RANK|LOCAL_RANK)=' > $OUT/rank.$p.txt; done
journalctl -k --since "1 hour ago" > $OUT/kernel.txt
nvidia-smi -q > $OUT/gpu.txt
for d in /sys/class/infiniband/*/ports/*; do echo "$d $(cat $d/state)"; done > $OUT/ib.txt
sleep 10
stacks py2
for p in $PIDS; do timeout 60 py-spy dump --native --pid $p > $OUT/native.$p.txt; done   # 会短暂暂停进程，放最后
