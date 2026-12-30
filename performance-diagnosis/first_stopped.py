# https://arganzheng.life/hangs-and-intermittent-stalls.html
import json, pickle, sys
from collections import defaultdict
from pathlib import Path

prefix = sys.argv[2]                                     # 文件名前缀，例如 rank_
last, state, members = {}, {}, {}                        # 都以 (rank, 通信组) 或通信组为键
files = {int(f.name[len(prefix):]): f for f in Path(sys.argv[1]).glob(prefix + "*")}
for r, f in sorted(files.items()):
    d = pickle.load(open(f, "rb"))
    for name, cfg in d["pg_config"].items():
        ranks = cfg["ranks"]
        members[name] = json.loads(ranks) if isinstance(ranks, str) else list(ranks)
        last.setdefault((r, name), -1)
    for e in d["entries"]:                               # 环形缓冲按时间先后，最后一条就是最新的
        if not e["is_p2p"]:
            key = (r, e["process_group"][0])
            last[key], state[key] = e["collective_seq_id"], e["state"]

seen = {r for r, _ in last}
waits = defaultdict(set)                                 # 谁在等谁
for (r, g), st in state.items():
    if st != "completed":
        late = [m for m in members[g] if last.get((m, g), -1) < last[r, g]]
        waits[r] |= set(late)
        print(f"rank {r}: 停在 {g} 的第 {last[r, g]} 次，"
              + (f"还没到的是 {late}" if late else "全组都到了"))
print("没有记录的 rank：", sorted({m for ms in members.values() for m in ms} - seen))
awaited = set().union(*waits.values()) if waits else set()
print("被别人等、自己没在等任何通信的 rank：", sorted(r for r in awaited if not waits.get(r)))
