# https://arganzheng.life/hangs-and-intermittent-stalls.html 第四章
"""构造 8 个 rank 的 Flight Recorder 记录，给 first_stopped.py 练手：python make_fr_records.py <目录>

张量并行组 tp0 = 0..3、tp1 = 4..7；数据并行组 dp0..dp3 = (0,4) (1,5) (2,6) (3,7)。rank 6 最先停下。
"""
import pickle, sys
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for r in range(8):
    tp, dp = f"tp{r // 4}", f"dp{r % 4}"
    pg = {tp: {"ranks": [r // 4 * 4 + i for i in range(4)]}, dp: {"ranks": [r % 4, r % 4 + 4]}}
    if r < 4:      # 做完了前向，在等另一份副本同步梯度
        last = [(tp, 812, "completed"), (dp, 97, "started")]
    elif r == 6:   # 停在两次通信之间，没有在等任何人
        last = [(dp, 96, "completed"), (tp, 811, "completed")]
    else:
        last = [(dp, 96, "completed"), (tp, 812, "started")]
    entries = [{"is_p2p": False, "process_group": (g, ""), "collective_seq_id": s, "state": st} for g, s, st in last]
    pickle.dump({"pg_config": pg, "entries": entries}, open(out / f"rank_{r}", "wb"))
