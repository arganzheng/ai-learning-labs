#!/usr/bin/env python3
"""train-ledger / cli.py -- states, FLOPs and the step-time bound for one model.

  python cli.py                                   # Llama 3 8B / 70B / 405B, s = 8192
  python cli.py --model 70b --tokens 4194304 --gpus 1024 --step-time 4.5
"""
import argparse

from ledger.model import llama3_8b, llama3_70b, llama3_405b
from ledger.memory import (state_bytes, activation_bytes_per_layer, activation_bytes,
                           llama_activation_bytes_per_layer, fmt)
from ledger.flops import (flops_per_token, flops_per_token_6n, step_time_lower_bound,
                          mfu, hfu, H100_SXM_BF16_DENSE)

MODELS = {"8b": llama3_8b, "70b": llama3_70b, "405b": llama3_405b}


def report(m, a):
    st = state_bytes(m, a.precision, a.optimizer)
    print(f"== {m.name}: L={m.layers} h={m.hidden} a={m.heads} kv={m.kv_heads} "
          f"f={m.ffn_hidden} V={m.vocab} s={m.seq_len}")
    print(f"  N = {m.params / 1e9:.2f} B   ({a.precision} + {a.optimizer}: {st.total / m.params:.0f} B/param)")
    print(f"  params {fmt(st.params_bytes)}  grads {fmt(st.grads_bytes)}  optim {fmt(st.optim_bytes)}"
          f"  resident {fmt(st.total)}")
    print(f"  activation/layer (b={a.micro_batch}): {fmt(activation_bytes_per_layer(m, a.micro_batch))} flash"
          f" | {fmt(activation_bytes_per_layer(m, a.micro_batch, flash=False))} materialised scores"
          f" | all layers + logits {fmt(activation_bytes(m, a.micro_batch))}")
    llama = llama_activation_bytes_per_layer(m, a.micro_batch)
    print(f"  Llama block/layer (b={a.micro_batch}): {fmt(llama)}"
          f" | all layers {fmt(m.layers * llama)}")
    print(f"  FLOPs/token: 6N = {flops_per_token_6n(m) / 1e9:.0f} GFLOP, with causal attention"
          f" = {flops_per_token(m) / 1e9:.0f} GFLOP;  one {m.seq_len}-token sequence on one H100"
          f" >= {step_time_lower_bound(m, m.seq_len, 1, a.peak):.2f} s")
    if a.tokens and a.gpus:
        t = step_time_lower_bound(m, a.tokens, a.gpus, a.peak)
        print(f"  {a.tokens / 2**20:.0f} Mi tokens/step on {a.gpus} GPUs: >= {t:.2f} s at 100%,"
              f" {t / a.mfu:.2f} s at {a.mfu:.0%} MFU")
        if a.step_time:
            tps = a.tokens / a.step_time
            print(f"  observed {a.step_time} s/step = {tps / 1e3:.0f} K tokens/s -> "
                  f"MFU {mfu(m, tps, a.gpus, a.peak):.1%}  HFU(selective) "
                  f"{hfu(m, tps, a.gpus, a.peak, 'selective'):.1%}  HFU(full) {hfu(m, tps, a.gpus, a.peak, 'full'):.1%}")
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="states, FLOPs and the step-time bound for one model")
    ap.add_argument("--model", choices=MODELS, help="default: all three")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--tokens", type=int, help="tokens per step (global batch)")
    ap.add_argument("--gpus", type=int)
    ap.add_argument("--peak", type=float, default=H100_SXM_BF16_DENSE)
    ap.add_argument("--mfu", type=float, default=0.4, help="target MFU")
    ap.add_argument("--step-time", type=float, help="observed seconds per step")
    args = ap.parse_args()
    for key in ([args.model] if args.model else MODELS):
        report(MODELS[key](), args)
