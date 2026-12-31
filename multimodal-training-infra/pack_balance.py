"""变长样本：同样的包，三种分法各卡要等多久（按公式估算，不含通信时间）。

  按 token 数   各包 token 数相近，等于不看算量
  按算量 LPT    整包重新分给各卡，一步末尾同步
  只重分图像    语言模型的包不动，每个微批在视觉编码前把图像重分，算完送回

只用 Python 标准库。
"""
import random
import statistics

P_LLM, L_LLM, D_LLM = 7.57e9, 36, 4096          # Qwen3-8B 语言模型：非嵌入参数 + 输出层
VIT_BLOCK, VIT_L, VIT_D = 411.1e6, 27, 1152      # Qwen3-VL-8B 视觉编码器
MERGER = 4608 * 4608 + 4608 * 4096               # 一个 merger 的参数
SEQ, RANKS, MB_PER_RANK = 4096, 8, 4


def vit_fwd(patches):
    linear = 2 * VIT_BLOCK * patches
    attn = 4 * VIT_L * patches * patches * VIT_D
    merger = 4 * 2 * MERGER * (patches // 4)     # merger 加 3 个 deepstack merger
    return linear + attn + merger


def llm_cost(pack):
    tokens = sum(s["tokens"] for s in pack)
    sq = sum(s["tokens"] ** 2 for s in pack)
    return 3 * (2 * P_LLM * tokens + 2 * L_LLM * D_LLM * sq)   # 因果 attention 只算下三角


def pack_cost(pack):
    return llm_cost(pack) + 3 * sum(vit_fwd(p) for s in pack for p in s["patches"])


def make_sample(rng):
    if rng.random() < 0.5:                       # 纯文本对话
        return {"tokens": rng.randint(200, 1500), "patches": []}
    sides = [rng.choice([512, 768, 1024]) for _ in range(rng.randint(1, 3))]
    patches = [(s // 16) ** 2 for s in sides]
    text = rng.randint(100, 800)
    return {"tokens": text + sum(p // 4 for p in patches), "patches": patches}


def ffd(samples, cap):
    bins, room = [], []
    for s in sorted(samples, key=lambda s: s["tokens"], reverse=True):
        for i, r in enumerate(room):
            if s["tokens"] <= r:
                bins[i].append(s)
                room[i] -= s["tokens"]
                break
        else:
            bins.append([s])
            room.append(cap - s["tokens"])
    return bins


def split_loads(costs, ranks, per_rank):
    """按 token 数分配：各包 token 数相近，等于不看算量，按到来的次序每卡取 per_rank 包。"""
    return [sum(costs[r * per_rank:(r + 1) * per_rank]) for r in range(ranks)]


def lpt(costs, ranks, per_rank):
    """按算量分配：从重到轻，每次给当前总算量最小、包数还没满的卡。"""
    loads, counts = [0.0] * ranks, [0] * ranks
    for c in sorted(costs, reverse=True):
        r = min((r for r in range(ranks) if counts[r] < per_rank), key=lambda r: loads[r])
        loads[r] += c
        counts[r] += 1
    return loads


def image_rebalance(packs, ranks, per_rank):
    """只重分图像：packs 按卡排好，每卡 per_rank 包，第 k 个微批由各卡的第 k 包组成。

    搬图像、送回特征都要各卡一起进入通信，所以每个微批有两个同步点：
    视觉编码等最慢的卡，语言模型也等最慢的卡。返回一步的时间（以 FLOPs 计）。
    """
    step = 0.0
    for k in range(per_rank):
        batch = [packs[r * per_rank + k] for r in range(ranks)]
        images = [3 * vit_fwd(p) for pack in batch for s in pack for p in s["patches"]]
        step += max(lpt(images, ranks, len(images))) + max(llm_cost(p) for p in batch)
    return step


def report(name, by_token, by_cost, by_image):
    """步时间由最重的卡决定，比较两种分配各步最重的卡。"""
    extra = statistics.mean(max(t) / max(c) - 1 for t, c in zip(by_token, by_cost))
    idle_t = statistics.mean(1 - statistics.mean(t) / max(t) for t in by_token)
    idle_c = statistics.mean(1 - statistics.mean(c) / max(c) for c in by_cost)
    image = statistics.mean(t / max(c) - 1 for t, c in zip(by_image, by_cost))
    print(f"{name}: 按 token 数多 {extra:.1%}（空等 {idle_t:.1%}），"
          f"只重分图像多 {image:.1%}，按算量 LPT 仍空等 {idle_c:.1%}")


def two_kinds(steps, rng):
    """16 个图文包（三张 1024² 的图）+ 16 个纯文本包，每卡 4 包。"""
    img = [{"tokens": SEQ, "patches": [4096] * 3}]
    txt = [{"tokens": 512, "patches": []}] * 8
    n_img = [4, 3, 2, 2, 2, 1, 1, 1]             # 文中图里那种分法：每卡的图文包数
    packs = [p for n in n_img for p in [img] * n + [txt] * (MB_PER_RANK - n)]
    even = lpt([pack_cost(p) for p in packs], RANKS, MB_PER_RANK)
    report("图里的分法", [split_loads([pack_cost(p) for p in packs], RANKS, MB_PER_RANK)], [even],
           [image_rebalance(packs, RANKS, MB_PER_RANK)])
    by_token, by_image = [], []
    for _ in range(steps):
        rng.shuffle(packs)
        by_token.append(split_loads([pack_cost(p) for p in packs], RANKS, MB_PER_RANK))
        by_image.append(image_rebalance(packs, RANKS, MB_PER_RANK))
    report("随机分配  ", by_token, [even] * steps, by_image)


def mixed(steps, rng):
    """样本长短、图像大小都随机：先各卡本地装包，再比较。"""
    by_token, by_cost, by_image = [], [], []
    for _ in range(steps):
        packs = []
        for _ in range(RANKS):                   # 每张卡本地攒样本、装包
            bins = ffd([make_sample(rng) for _ in range(40)], SEQ)
            rng.shuffle(bins)                    # FFD 先装长样本，不打乱就总取到带图的重箱
            packs += bins[:MB_PER_RANK]
        costs = [pack_cost(p) for p in packs]
        by_token.append(split_loads(costs, RANKS, MB_PER_RANK))
        by_cost.append(lpt(costs, RANKS, MB_PER_RANK))
        by_image.append(image_rebalance(packs, RANKS, MB_PER_RANK))
    report("混合样本  ", by_token, by_cost, by_image)


def sync_every_microbatch(steps, rng):
    """换一个同步点：每个微批都同步一次（torchtitan 的 FSDP 默认如此），每步 1 个微批。"""
    img, txt = [{"tokens": SEQ, "patches": [4096] * 3}], [{"tokens": 512, "patches": []}] * 8
    whole = image = floor = 0.0
    for _ in range(steps):
        packs = [img] * 4 + [txt] * 4
        rng.shuffle(packs)
        whole += max(pack_cost(p) for p in packs)
        image += image_rebalance(packs, RANKS, 1)
        floor += statistics.mean(pack_cost(p) for p in packs)
    print(f"每微批同步: 不均衡多 {whole / floor - 1:.1%}，只重分图像多 {image / floor - 1:.1%}（比各卡平均算量）")


if __name__ == "__main__":
    two_kinds(2000, random.Random(0))
    mixed(200, random.Random(0))
    sync_every_microbatch(1, random.Random(0))
