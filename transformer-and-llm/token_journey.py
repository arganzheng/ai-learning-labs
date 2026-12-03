"""token_journey.py — 文章 02《一个 token 的旅程：训练侧与推理侧》的全部数字。

一个自带 KV cache 的极小 GPT（结构与 nanoGPT 一致），做六件事：
  1. 训练侧前向：打印每一站的形状（B=2, T=5, d=8, V=16）
  2. 一次前向算 T 个 loss：teacher forcing，逐位置 loss；位置 0 的 16 个概率
  3. 反向：哪些参数拿到梯度（wpe 没查到的行梯度为 0）、为反向保存了多少激活
  4. 优化器走一步：一个参数的 g、m、v、改动与手算对拍；不清零时 .grad 累加；
     同一 batch 的 loss 下降；连续更新时正确答案的概率怎么变
  4b. 采样：同一组 logits 上的贪心、温度、top-k
  5. 推理侧：prefill → decode；有 / 无 KV cache 的输出逐 token 一致
  5b. 序列长到上下文上限后裁掉最左边的 token：位置全变，旧 K、V 作废
  6. 计时：d=64、4 层，prompt 256 + 生成 256，无 cache 每步重算 vs 有 cache 只算一个 token
  6b. 生成长度 → 加速比；一次前向 1 个 token 与 384 个 token 的耗时

运行：python token_journey.py    依赖：torch（CPU）；6b 在老笔记本 CPU 上约 2 分钟
"""
import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# ---------------------------------------------------------------------------
# 模型：与 nanoGPT 同构，多一个可选的 KV cache
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, block_size):
        super().__init__()
        self.c_attn = nn.Linear(d, 3 * d)          # 一次算出 Q、K、V
        self.c_proj = nn.Linear(d, d)               # W_O
        self.n_head, self.d = n_head, d
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

    def forward(self, x, cache=None):
        B, T, d = x.shape
        q, k, v = self.c_attn(x).split(d, dim=2)
        q = q.view(B, T, self.n_head, d // self.n_head).transpose(1, 2)   # [B, h, T, d_h]
        k = k.view(B, T, self.n_head, d // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, d // self.n_head).transpose(1, 2)
        if cache is not None:                       # decode：把旧 K、V 接在前面，新 token 只算自己的
            if cache["k"] is not None:
                k = torch.cat([cache["k"], k], dim=2); v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.size(2)                               # key 的个数（有 cache 时 = 历史长度 + T）
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))          # [B, h, T, S]
        att = att.masked_fill(self.mask[:, :, S - T:S, :S] == 0, float("-inf"))   # 最后 T 行的 causal mask
        y = F.softmax(att, dim=-1) @ v              # [B, h, T, d_h]
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, d))

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__(); self.c_fc = nn.Linear(d, 4 * d); self.c_proj = nn.Linear(4 * d, d)
    def forward(self, x): return self.c_proj(F.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, d, n_head, block_size):
        super().__init__(); self.ln_1 = nn.LayerNorm(d); self.attn = CausalSelfAttention(d, n_head, block_size); self.ln_2 = nn.LayerNorm(d); self.mlp = MLP(d)
    def forward(self, x, cache=None):
        x = x + self.attn(self.ln_1(x), cache)
        return x + self.mlp(self.ln_2(x))

class TinyGPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head, block_size):
        super().__init__()
        self.wte = nn.Embedding(vocab, d); self.wpe = nn.Embedding(block_size, d)
        self.blocks = nn.ModuleList([Block(d, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False); self.lm_head.weight = self.wte.weight   # tie
        self.block_size = block_size
        for m in self.modules():                       # nanoGPT 的初始化：正态 std 0.02，否则随机 logits 太大、loss 远超 ln V
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, caches=None, pos_offset=0):
        B, T = idx.shape
        pos = torch.arange(pos_offset, pos_offset + T)
        x = self.wte(idx) + self.wpe(pos)
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if caches is None else caches[i])
        logits = self.lm_head(self.ln_f(x))           # [B, T, V]
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))   # targets 是切片、不连续，view 会报错（Infra PyTorch 02）
        return logits, loss

def section(t): print(f"\n== {t}")

# ---------------------------------------------------------------------------
# 1. 训练侧前向：每一站的形状
# ---------------------------------------------------------------------------
V, d, L, H, CTX = 16, 8, 2, 2, 8
model = TinyGPT(V, d, L, H, CTX)
B, T = 2, 5
idx = torch.randint(0, V, (B, T + 1))                 # 取 T+1 个 token：前 T 个是输入，后 T 个是目标
x, y = idx[:, :-1], idx[:, 1:]
section(f"1. 训练侧前向的形状：B={B} 句、T={T} 个 token、d={d}、V={V}、{L} 层 {H} 头")
shapes = []
def hook(name):
    def f(m, inp, out): shapes.append((name, tuple(out.shape) if torch.is_tensor(out) else '-'))
    return f
hs = [model.wte.register_forward_hook(hook("wte 查表")), model.wpe.register_forward_hook(hook("wpe 查表"))]
for i, blk in enumerate(model.blocks):
    hs += [blk.attn.c_attn.register_forward_hook(hook(f"block{i}.attn.c_attn（QKV 合在一起）")),
           blk.attn.register_forward_hook(hook(f"block{i}.attn 输出")),
           blk.mlp.c_fc.register_forward_hook(hook(f"block{i}.mlp.c_fc（放大 4 倍）")),
           blk.mlp.register_forward_hook(hook(f"block{i}.mlp 输出")),
           blk.register_forward_hook(hook(f"block{i} 输出（残差流）"))]
hs += [model.ln_f.register_forward_hook(hook("ln_f")), model.lm_head.register_forward_hook(hook("lm_head → logits"))]
logits, loss = model(x, y)
for h in hs: h.remove()
print(f"输入 idx: {tuple(x.shape)}  目标 targets: {tuple(y.shape)}")
for n, s in shapes: print(f"  {n:38s} {s}")
print(f"loss（标量）: {loss.item():.4f}   ≈ ln(16) = {math.log(16):.4f}（随机初始化时每个位置在 16 个 token 里乱猜）")

# ---------------------------------------------------------------------------
# 2. 一次前向算 T 个 loss
# ---------------------------------------------------------------------------
section("2. teacher forcing：T 个位置同时各预测自己的下一个 token")
print("第 0 句的输入 :", x[0].tolist()); print("第 0 句的目标 :", y[0].tolist(), "（就是输入右移一位）")
per_pos = F.cross_entropy(logits[0], y[0], reduction="none")
for t in range(T):
    print(f"  位置 {t}: 看到 {x[0, :t+1].tolist()} → 预测第 {t+1} 个 token，正确答案 {y[0, t].item():2d}，"
          f"模型给它的概率 {F.softmax(logits[0, t], -1)[y[0, t]].item():.3f}，loss {per_pos[t].item():.3f}")
print(f"T 个 loss 的平均 = {per_pos.mean().item():.4f}（就是上面的 loss；两句话一起平均）")
z0 = logits[0, 0]                                   # 位置 0 的 16 个 logits（分数）
print("位置 0 的 16 个 logits（下标 = token 编号）:")
print("  " + "  ".join(f"{i}:{z0[i].item():+.3f}" for i in range(8)))
print("  " + "  ".join(f"{i}:{z0[i].item():+.3f}" for i in range(8, V)))
print(f"  softmax：token 3 的 e^z = {z0[3].exp().item():.3f}，16 个 e^z 的和 = {z0.exp().sum().item():.3f}，"
      f"概率 = {z0[3].exp().item():.3f} / {z0.exp().sum().item():.3f} = {(z0[3].exp() / z0.exp().sum()).item():.4f}")
p0 = F.softmax(logits[0, 0], -1)                    # 位置 0 的 16 个 logits 过 softmax，得到 16 个概率
print("位置 0 的 16 个概率（下标 = token 编号）:")
print("  " + "  ".join(f"{i}:{p0[i].item():.3f}" for i in range(8)))
print("  " + "  ".join(f"{i}:{p0[i].item():.3f}" for i in range(8, V)))
print(f"  和 = {p0.sum().item():.3f}；均匀乱猜是 1/16 = {1 / V:.4f}；正确答案 3 的概率 {p0[3].item():.4f}，loss = -ln({p0[3].item():.4f}) = {-math.log(p0[3].item()):.3f}")

# ---------------------------------------------------------------------------
# 3. 反向：谁拿到梯度、为反向保存了什么
# ---------------------------------------------------------------------------
section("3. 反向传播：每个参数都拿到一份和自己同形状的梯度")
loss.backward()
n_params = sum(p.numel() for p in model.parameters())
for name, p in list(model.named_parameters())[:6]:
    print(f"  {name:28s} 参数 {str(tuple(p.shape)):12s} 梯度范数 {p.grad.norm().item():.4f}")
print(f"  wpe.weight.grad 各行的范数（T = {T}，前向只查了第 0～{T - 1} 行）:")
gn = model.wpe.weight.grad.norm(dim=1).tolist()      # 一行 = 一个位置的向量
for r0 in (0, 4): print("    " + "  ".join(f"第 {i} 行 {gn[i]:.4f}" for i in range(r0, r0 + 4)))
print(f"  ……共 {sum(1 for _ in model.parameters())} 个参数张量、{n_params:,} 个数，每个都有 .grad")
print(f"  为了算这些梯度，前向时每层要存下：LayerNorm 的输入、Q/K/V、attention 权重 [B,h,T,T]、FFN 的 4d 维中间量……")
print(f"  这就是「激活值」显存：与 B × T 成正比，训练长上下文时它比参数本身还大（第十篇算账）")

# ---------------------------------------------------------------------------
# 4. 优化器走一步
# ---------------------------------------------------------------------------
section("4. AdamW 走一步：同一个 batch 的 loss 下降")
import copy
twin = copy.deepcopy(model)                           # 另拷一份，在同一个 batch 上多走几步，看正确答案的概率怎么变（不影响后面的推理）
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
before = loss.item()
W = model.wte.weight                                  # 看 wte.weight 第 3 行（token 3 的向量）的前 4 个数
w_old, g = W[3, :4].detach().clone(), W.grad[3, :4].clone()
lnw = model.blocks[0].ln_1.weight                     # 再看一个梯度很小的参数
lnw_old, lng = lnw[0].item(), lnw.grad[0].item()
opt.step()
st = opt.state[W]                                     # 优化器为 wte.weight 保存的状态
m, v = st["exp_avg"][3, :4], st["exp_avg_sq"][3, :4]
lr, b1, b2, eps, wd = 1e-2, 0.9, 0.999, 1e-8, 0.01    # AdamW 的默认 betas、eps、weight_decay
fmt = lambda t, f: "  ".join(format(a, f) for a in t.tolist())
print("  wte.weight[3, 0:4]（token 3 的向量的前 4 个数）在这一步里：")
print(f"    更新前的参数 w            {fmt(w_old, '+.5f')}")
print(f"    梯度 g = .grad            {fmt(g, '+.5f')}")
print(f"    m = exp_avg    = 0.1 g    {fmt(m, '+.6f')}")
print(f"    v = exp_avg_sq = 0.001 g² {fmt(v, '.3e')}")
mh, vh = m / (1 - b1), v / (1 - b2)                   # 第 1 步的偏差修正：除以 1 - β^1
print(f"    修正后 m̂ = m / 0.1        {fmt(mh, '+.5f')}")
print(f"    修正后 √v̂ = √(v / 0.001)  {fmt(vh.sqrt(), '.5f')}")
print(f"    Adam 的一步 lr·m̂/(√v̂+eps) {fmt(lr * mh / (vh.sqrt() + eps), '+.5f')}")
print(f"    权重衰减 lr·wd·w          {fmt(lr * wd * w_old, '+.7f')}")
print(f"    手算的新参数              {fmt(w_old - lr * wd * w_old - lr * mh / (vh.sqrt() + eps), '+.5f')}")
print(f"    优化器写回的新参数        {fmt(W[3, :4].detach(), '+.5f')}")
print(f"  梯度很小的参数 blocks.0.ln_1.weight[0]：梯度 {lng:+.6f}，参数 {lnw_old:.5f} → {lnw[0].item():.5f}，"
      f"变化 {lnw[0].item() - lnw_old:+.5f}")
g1 = W.grad[3, :4].clone()                            # 不清零就再反向一次：梯度是累加的
_, l2 = twin(x, y); twin.zero_grad(set_to_none=True); l2.backward(); ga = twin.wte.weight.grad[3, :4].clone()
_, l2 = twin(x, y); l2.backward(); gb = twin.wte.weight.grad[3, :4].clone()
print("  不调 zero_grad，同一个 batch 再反向一次（参数没变）：")
print(f"    第 1 次反向之后的 .grad   {fmt(ga, '+.5f')}")
print(f"    第 2 次反向之后的 .grad   {fmt(gb, '+.5f')}   是第 1 次的 {(gb / ga).mean().item():.1f} 倍")
twin.zero_grad(set_to_none=True)
opt.zero_grad(set_to_none=True)
_, after = model(x, y)
print(f"  更新前 {before:.4f} → 更新后 {after.item():.4f}（同一 batch；真实训练每步换一个新 batch）")
print("  同一个 batch 连续更新：位置 0（看到 [5]，正确答案 3）的 logit、概率和 loss")
opt2 = torch.optim.AdamW(twin.parameters(), lr=1e-2); twin.zero_grad(set_to_none=True)
for step in range(101):
    lg, ls = twin(x, y)
    if step in (0, 1, 2, 5, 10, 20, 50, 100):
        pr = F.softmax(lg[0, 0], -1)
        print(f"    更新 {step:3d} 步：token 3 的 logit {lg[0, 0, 3].item():+.3f}  概率 {pr[3].item():.3f}  "
              f"位置 0 的 loss {-math.log(pr[3].item()):.3f}  batch 的 loss {ls.item():.4f}")
    if step == 100: p100 = pr
    if step == 20: z20 = lg[0, 0].detach().clone()   # 留着给第 5 节的采样用
    opt2.zero_grad(set_to_none=True); ls.backward(); opt2.step()
print("  更新 100 步之后位置 0 的 16 个概率:")
print("    " + "  ".join(f"{i}:{p100[i].item():.3f}" for i in range(8)))
print("    " + "  ".join(f"{i}:{p100[i].item():.3f}" for i in range(8, V)))

section("4b. 从分布里抽一个 token：贪心、温度、top-k（用更新 20 步之后位置 0 的 16 个 logits）")
def show(tag, p): print(f"  {tag}\n    " + "  ".join(f"{i}:{p[i].item():.3f}" for i in range(8)) + "\n    " + "  ".join(f"{i}:{p[i].item():.3f}" for i in range(8, V)))
p_t1 = F.softmax(z20, -1); show("温度 1（原样 softmax）的 16 个概率:", p_t1)
print(f"  贪心：取概率最大的，token {p_t1.argmax().item()}，每次都一样")
gen = torch.Generator().manual_seed(0)
draw = lambda p: torch.multinomial(p, 10, replacement=True, generator=gen).tolist()
print(f"  温度 1，按概率抽 10 次:   {draw(p_t1)}")
p_t05 = F.softmax(z20 / 0.5, -1); show("温度 0.5（logits 先除以 0.5）的 16 个概率:", p_t05)
print(f"  温度 0.5，按概率抽 10 次: {draw(p_t05)}")
p_t2 = F.softmax(z20 / 2.0, -1)
print(f"  温度 2：最大的概率从 {p_t1.max().item():.3f} 降到 {p_t2.max().item():.3f}，抽 10 次: {draw(p_t2)}")
topv, topi = z20.topk(3); zk = torch.full_like(z20, float("-inf")); zk[topi] = topv; p_k = F.softmax(zk, -1)
print("  top-k = 3：只留分数最高的 3 个 token，其余概率变成 0，留下的重新归一:")
print("    " + "、".join(f"token {i}（{p_t1[i].item():.3f} → {p_k[i].item():.3f}）" for i in topi.tolist()))
print(f"  top-k = 3，按概率抽 10 次: {draw(p_k)}")

# ---------------------------------------------------------------------------
# 5. 推理侧：prefill → decode，有 / 无 KV cache 一致
# ---------------------------------------------------------------------------
section("5. 推理：prefill 一次算完 prompt，decode 每步只算一个新 token")
model.eval()
prompt = torch.tensor([[3, 7, 1]])                    # 3 个 token 的 prompt
with torch.no_grad():
    # (a) 无 cache：每生成一个 token 就把整段重算一遍
    seq_a = prompt.clone()
    for step in range(5):
        logits, _ = model(seq_a)                       # 重算全部 [1, 当前长度]
        nxt = logits[:, -1].argmax(-1, keepdim=True)   # 只用最后一个位置的分布（贪心）
        seq_a = torch.cat([seq_a, nxt], 1)
    # (b) 有 cache：prefill 算 prompt 并存 K、V；之后每步只喂 1 个 token
    caches = [{"k": None, "v": None} for _ in range(L)]
    logits, _ = model(prompt, caches=caches, pos_offset=0)           # prefill：[1, 3]
    print(f"  prefill：输入 {tuple(prompt.shape)}，每层 cache 里 K 的形状 {tuple(caches[0]['k'].shape)}  [B, h, 已有 token 数, d_h]")
    seq_b = prompt.clone(); nxt = logits[:, -1].argmax(-1, keepdim=True)
    for step in range(5):
        seq_b = torch.cat([seq_b, nxt], 1)
        logits, _ = model(nxt, caches=caches, pos_offset=seq_b.size(1) - 1)   # decode：只算这 1 个 token
        print(f"  decode 第 {step+1} 步：输入形状 {tuple(nxt.shape)}，cache 里 K 变成 {tuple(caches[0]['k'].shape)}，新 token {nxt.item()}")
        nxt = logits[:, -1].argmax(-1, keepdim=True)
print(f"  无 cache 生成: {seq_a[0].tolist()}\n  有 cache 生成: {seq_b[0].tolist()}\n  两者一致: {torch.equal(seq_a, seq_b)}")

section("5b. 序列长到上下文上限 8 之后：裁掉最左边的 token，旧的 K、V 不能再用")
def layer_k(seq):                                     # 无 cache 前向一遍，取出每层的 K：[层][B, h, T, d_h]
    cs = [{"k": None, "v": None} for _ in range(L)]; model(seq, caches=cs); return [c["k"][0] for c in cs]
with torch.no_grad():
    full = torch.tensor([[3, 7, 1, 14, 0, 0, 0, 0]])  # 上面生成的 8 个 token，已到上限
    try: model(torch.cat([full, torch.tensor([[0]])], 1))
    except Exception as e: print(f"  直接送进 9 个 token：{type(e).__name__}（wpe 只有 8 行，位置 8 查不到）")
    nxt = model(full)[0][:, -1].argmax(-1, keepdim=True)
    seq9 = torch.cat([full, nxt], 1); cond = seq9[:, -CTX:]          # nanoGPT 的做法：idx[:, -block_size:]
    print(f"  第 9 个 token 是 {nxt.item()}；裁掉最左边 1 个之后送进模型的是 {cond[0].tolist()}")
    print("  留下的 7 个旧 token，位置编号各减 1：" + "  ".join(f"{t}:{i + 1}→{i}" for i, t in enumerate(cond[0, :-1].tolist())))
    k_old, k_new = layer_k(full), layer_k(cond)       # 同一批 token：裁之前在位置 1～7，裁之后在位置 0～6
    for li in range(L):
        diff = (k_old[li][:, 1:, :] - k_new[li][:, :-1, :]).abs()
        print(f"  第 {li} 层：这 7 个 token 裁之前与裁之后的 K，最大相差 {diff.max().item():.4f}（K 的数值范围 ±{k_old[li].abs().max().item():.4f}）")
    print(f"  所以 cache 里的 K、V 全部作废：这一步要把 {CTX} 个 token 重新前向一遍，之后每生成一个 token 都是如此")

# ---------------------------------------------------------------------------
# 6. 计时：为什么 KV cache 让 decode 从 O(T²) 变成 O(T)
# ---------------------------------------------------------------------------
section("6. 计时：d=64、4 层 4 头，prompt 256 个 token、生成 256 个（CPU）")
big = TinyGPT(vocab=256, d=64, n_layer=4, n_head=4, block_size=1024).eval()
prompt = torch.randint(0, 256, (1, 256))
def gen_time(n_new, use_cache, per_step=None):
    with torch.no_grad():
        t0 = time.perf_counter()
        if not use_cache:
            seq = prompt.clone()
            for _ in range(n_new):
                lg, _ = big(seq); seq = torch.cat([seq, lg[:, -1].argmax(-1, keepdim=True)], 1)
        else:
            cs = [{"k": None, "v": None} for _ in range(4)]
            lg, _ = big(prompt, caches=cs); nx = lg[:, -1].argmax(-1, keepdim=True); n = prompt.size(1)
            for _ in range(n_new):
                t1 = time.perf_counter()
                lg, _ = big(nx, caches=cs, pos_offset=n); n += 1; nx = lg[:, -1].argmax(-1, keepdim=True)
                if per_step is not None: per_step.append(time.perf_counter() - t1)
        return time.perf_counter() - t0
gen_time(64, False); gen_time(256, True)                               # 预热
t_full = min(gen_time(256, False) for _ in range(5)); t_cache = min(gen_time(256, True) for _ in range(5))   # 各取 5 次里最快的一次
kv_bytes = 4 * 2 * 512 * 64 * 4   # 4 层 × (K+V) × 512 token × d=64 × fp32 4 B
print(f"  无 cache（每步重算整段，长度 256→512）: {t_full:.2f} s")
print(f"  有 cache（每步只算 1 个 token）       : {t_cache:.2f} s   快 {t_full / t_cache:.1f} 倍")
print(f"  代价：cache 里存着 4 层 × K、V × 512 token × 64 维 × 4 B = {kv_bytes / 1024:.0f} KiB；"
      f"Llama-3-8B 每个 token 的 KV 是 128 KiB（第六篇）")

section("6b. 生成长度 → 加速比（同一个模型，prompt 256 个 token）")
print("  生成个数  无 cache 算的位置数  有 cache 算的位置数  位置数之比   无 cache    有 cache   实测加速比")
for n_new in (16, 64, 256, 768):
    pos_full = sum(256 + k for k in range(n_new)); pos_cache = 256 + n_new
    if n_new == 256: tf, tc = t_full, t_cache                         # 第 6 段量过的那一组，不再重量
    else: tf = min(gen_time(n_new, False) for _ in range(5)); tc = min(gen_time(n_new, True) for _ in range(5))
    print(f"  {n_new:6d}  {pos_full:14,d}  {pos_cache:16,d}  {pos_full / pos_cache:9.1f}   {tf:7.3f} s  {tc:7.3f} s  {tf / tc:8.1f}")
with torch.no_grad():
    def once(T_, reps=200):
        xx = torch.randint(0, 256, (1, T_)); best = float("inf")
        for _ in range(3):                                            # 取 3 轮里最快的一轮
            t0 = time.perf_counter()
            for _ in range(reps): big(xx)
            best = min(best, (time.perf_counter() - t0) / reps * 1e3)
        return best
    t1, t384 = once(1), once(384)
print(f"  一次前向的耗时：1 个 token {t1:.3f} ms，384 个 token {t384:.3f} ms，位置数差 384 倍，耗时只差 {t384 / t1:.1f} 倍")

section("6c. 有 cache 时每一步 decode 的耗时：cache 越长越慢多少，慢在哪")
runs = []
for _ in range(5):
    ps = []; gen_time(768, True, ps); runs.append(ps)
best = [min(r[i] for r in runs) for i in range(768)]                  # 每一步取 5 次里最快的一次
for a in (0, 256, 704):
    print(f"  cache 里已有 {256 + a:4d}~{256 + a + 64:4d} 个 token：每步 {sum(best[a:a + 64]) / 64 * 1e3:.3f} ms")
with torch.no_grad():
    print("  其中把新 token 的 K、V 接到 cache 上（4 层合计）：")
    for S in (256, 1024):
        k = torch.randn(1, 4, S, 16); nk = torch.randn(1, 4, 1, 16); buf = torch.empty(1, 4, 1025, 16)
        t0 = time.perf_counter()
        for _ in range(2000): torch.cat([k, nk], 2); torch.cat([k, nk], 2)
        t_cat = (time.perf_counter() - t0) / 2000 * 4 * 1e3
        t0 = time.perf_counter()
        for _ in range(2000): buf[:, :, S:S + 1] = nk; buf[:, :, S:S + 1] = nk
        t_pre = (time.perf_counter() - t0) / 2000 * 4 * 1e3
        print(f"    cache 里已有 {S:4d} 个 token：torch.cat（复制整份 cache）{t_cat:.3f} ms；写进预先分配好的张量 {t_pre:.3f} ms")
