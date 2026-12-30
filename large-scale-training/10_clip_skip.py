"""《训练稳定性》第五章第 3 节：同一段坏 batch 下，不裁剪 / 裁剪 / 裁剪并跳过异常步的更新。
用法：python 10_clip_skip.py [--seeds 0 1] [--json out.json]；CPU 十几秒。模型、数据与 10_stab_toys.py spike 相同。"""
import argparse, importlib.util, json, os, statistics
import torch, torch.nn as nn

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("stab_toys", os.path.join(here, "10_stab_toys.py"))
st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
V, S = st.V, st.S


def run(seed, clip, guard=None, steps=300, lr=1e-3):
    """guard=k：裁剪前范数超过前 50 步中位数的 k 倍，就不更新参数与优化器状态。"""
    model, mask = st._make_model(seed), st._causal_mask(S - 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve, recent, skipped = {}, [], []
    for step in range(steps):
        x, y = st._batch(step, bad=st.BAD0 <= step < st.BAD1)          # 第 150–155 步是均匀随机 token
        loss = nn.functional.cross_entropy(model["head"](model["enc"](model["emb"](x), mask=mask)).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip or 1e9).item()
        if guard and step > 100 and gn > guard * statistics.median(recent[-50:]):
            skipped.append(step)
        else:
            opt.step(); recent.append(gn)
        curve[step] = (loss.item(), gn)
    return curve, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--json")
    a = ap.parse_args(); torch.set_num_threads(4); out = {}
    for seed in a.seeds:
        nc, c1 = run(seed, None)[0], run(seed, 1.0)[0]
        gd, skipped = run(seed, 1.0, guard=10)
        out[seed] = dict(noclip=nc, clip1=c1, guard=gd, skipped=skipped)
        print(f"seed {seed}  跳过的步 {skipped}\n step   不裁剪  裁剪1.0  裁剪+跳过")
        for s in (149, 150, 155, 156, 160, 170, 180, 200, 250, 299):
            print(f"{s:5d}  {nc[s][0]:7.3f}  {c1[s][0]:7.3f}  {gd[s][0]:7.3f}")
    if a.json:
        json.dump(out, open(a.json, "w"))
