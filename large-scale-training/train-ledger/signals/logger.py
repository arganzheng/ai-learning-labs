# train-ledger/signals/logger.py
"""Per-step numerical signal logger -> JSONL.  One file per rank.

用法（纯 PyTorch 循环）：
    sig = SignalLogger("signals/rank0.jsonl", model, rank=0)
    sig.attach_attention_hooks(model, module_filter=lambda n, m: n.endswith("attention"))
    for step, batch in enumerate(loader):
        loss = model(batch).loss; loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)     # 返回 clip 前范数
        opt.step(); sched.step()
        sig.log(step, loss=loss.item(), grad_norm=gn.item(), lr=sched.get_last_lr()[0],
                consumed_samples=(step + 1) * global_batch, skipped=0)   # 要在 zero_grad() 之前：数的是梯度里的零
        opt.zero_grad()

get_total_norm 需要 较新的 PyTorch（2.2 里还没有）。参数被 TP / FSDP 切开时，param_norm 与零的个数只是本 rank 那一片，要另外归约。
"""
import json, math, time
import torch


class SignalLogger:
    def __init__(self, path, model, rank=0):
        self.f = open(path, "a", buffering=1)      # 行缓冲：进程被杀也不丢已写的行
        self.model, self.rank = model, rank
        self._max_logit = torch.zeros((), device="cuda") if torch.cuda.is_available() else torch.zeros(())
        self._hooks = []

    # --- 注意力 logit 最大值：在 softmax 之前的 scores 上挂 hook ---------------------------------
    def attach_attention_hooks(self, model, module_filter):
        """module_filter(name, module) -> bool；被选中的模块需在 forward 返回值或属性里暴露 scores。
        这里演示最通用的一种：模块把 q、k 作为 forward 的前两个输入（(b, a, s, d)），hook 自己算 max(q·k^T/sqrt(d))。
        对 FlashAttention / TE fused attention 拿不到 scores，用 Megatron 的 log_max_attention_logit 代替。"""
        def pre_hook(mod, args):
            q, k = args[0], args[1]
            with torch.no_grad():
                s = torch.einsum("bahd,bakd->bahk", q[:, :, :512].float(), k[:, :, :512].float()) / math.sqrt(q.shape[-1])
                self._max_logit = torch.maximum(self._max_logit, s.amax())
        for name, m in model.named_modules():
            if module_filter(name, m):
                self._hooks.append(m.register_forward_pre_hook(pre_hook))

    # --- 参数范数与梯度里零的个数 ------------------------------------------------------------------
    @torch.no_grad()
    def param_norm(self):
        return torch.nn.utils.get_total_norm([p.detach() for p in self.model.parameters()], 2.0).item()

    @torch.no_grad()
    def num_zeros_in_grad(self):
        n = 0
        for p in self.model.parameters():
            if p.grad is not None:
                n += (p.grad.numel() - torch.count_nonzero(p.grad)).item()
        return n

    def log(self, step, *, loss, grad_norm, lr, consumed_samples, **extra):
        rec = {
            "t": time.time(), "step": step, "rank": self.rank,
            "loss": loss, "grad_norm": grad_norm, "param_norm": self.param_norm(),
            "lr": lr,
            "num_zeros_in_grad": self.num_zeros_in_grad(),
            "max_attn_logit": float(self._max_logit) if self._hooks else None,
            "consumed_samples": consumed_samples, **extra,
        }
        self.f.write(json.dumps(rec) + "\n")
        self._max_logit.zero_()

    def close(self):
        for h in self._hooks: h.remove()
        self.f.close()
