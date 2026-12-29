"""最小的 GPT 训练脚本：五步循环，模型类直接用 nanoGPT 的 model.py。

对应文章：https://arganzheng.life/nanogpt-train-py-and-training-a-model-that-writes.html 第三章。
先准备数据：python data/shakespeare_char/prepare.py，再在本目录运行：python min_train.py（CPU 约 10 秒）。
输出见 ../expected/min_train.txt。
"""
import pickle
import numpy as np
import torch
from model import GPTConfig, GPT

torch.manual_seed(1337)
folder = 'data/shakespeare_char/'
data = np.fromfile(folder + 'train.bin', dtype=np.uint16)
data = torch.from_numpy(data.astype(np.int64))         # 1,003,854 个编号
itos = pickle.load(open(folder + 'meta.pkl', 'rb'))['itos']

B, T = 16, 32
model = GPT(GPTConfig(vocab_size=65, block_size=T, n_layer=2, n_head=2, n_embd=64))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

def sample(n):                                         # 从换行符（编号 0）开始续写 n 个字符
    ids = model.generate(torch.zeros((1, 1), dtype=torch.long), n)
    return ''.join(itos[i] for i in ids[0].tolist())

print("训练前：" + sample(100))
for step in range(501):
    ix = torch.randint(len(data) - T, (B,))
    x = torch.stack([data[i : i+T] for i in ix])
    y = torch.stack([data[i+1 : i+1+T] for i in ix])
    logits, loss = model(x, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if step % 100 == 0:
        print(f"step {step}: loss {loss.item():.4f}")
print("训练后：" + sample(100))
