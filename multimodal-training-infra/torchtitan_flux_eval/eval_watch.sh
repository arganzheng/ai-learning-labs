#!/usr/bin/env bash
# 发现训练写完的新 checkpoint，就加载它生成一批图
set -euo pipefail
# 训练的输出目录，checkpoint 在 $RUN/checkpoint/step-N
RUN=${RUN:-/shared/flux_run}
# 每行一个 prompt，行数要不少于评测卡数
export EVAL_PROMPTS=${EVAL_PROMPTS:-./eval_prompts.txt}
done_steps=" "
while true; do
  for d in "$RUN"/checkpoint/step-*; do
    [ -f "$d/.metadata" ] || continue          # DCP 写完才有 .metadata
    step=${d##*step-}
    case "$done_steps" in *" $step "*) continue ;; esac
    EVAL_OUT="eval/step-$step" \
    ENTRYPOINT=torchtitan.models.flux.inference.infer \
    MODULE=flux_eval_recipes CONFIG=flux_dev_async_eval NGPU=8 \
      ./run_train.sh --output-dir "$RUN" --resume-step "$step"
    done_steps="$done_steps$step "
  done
  sleep 60
done
