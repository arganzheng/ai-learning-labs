"""mfu_breakdown.py 的七个合成用例：按已知的时长造 trace，七项都要按构造值读出来。

    python tests/test_mfu_breakdown.py        # 纯标准库，不需要 GPU；trace 写在临时目录
"""
import os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from mfu_breakdown import breakdown
from synth_trace import build, mb


def show(tag, paths, ideal, expect):
    r, rows = breakdown(paths, ideal)
    vals = {k.split()[1]: round(v, 4) for k, v in rows}
    tot = ideal + sum(v for _, v in rows)
    print(f"{tag}\n  step {r['step_s']:.3f}  " + "  ".join(f"{k}={v}" for k, v in vals.items()) + f"  ideal+7={tot:.3f}")
    for k, v in expect.items():
        assert abs(vals[k] - v) < 1e-3, (tag, k, vals[k], v)
    assert abs(tot - r["step_s"]) < 1e-6


TMP = tempfile.TemporaryDirectory(prefix="mfu_trace_")      # 进程退出时自动删
os.chdir(TMP.name)
# 1 m=1 full recompute
f,b=mb(True); build(f+b,'t1.json'); show("1 m=1 full recompute",['t1.json'],0.030,{'recompute':0.010})
# 2 m=4 1F1B-like, no recompute: F1 F2 B1 F3 B2 F4 B3 B4
F,B=mb(False); plan=F+F+B+F+B+F+B+B; build(plan,'t2.json'); show("2 m=4 no recompute",['t2.json'],0.120,{'recompute':0.0})
# 3 m=4 with full recompute
F,B=mb(True); plan=F+F+B+F+B+F+B+B; build(plan,'t3.json'); show("3 m=4 full recompute",['t3.json'],0.120,{'recompute':0.040})
# 4 async lag: CPU runs far ahead of GPU (launch ts precede execution by 15 ms)
F,B=mb(False); build(F+F+B+F+B+F+B+B,'t4.json',lag=15000); show("4 m=4, GPU lags CPU by 15 ms",['t4.json'],0.120,{'recompute':0.0})
# 5 bubble + exposed comm + data wait + idle, two ProfilerSteps
F,B=mb(False); plan=[('loader',None,1),('p2p','fwd',3)]+F+B+[('idle',None,2),('coll','bwd',4)]
build(plan,'t5.json',step_count=2); show("5 bubble/comm/data/idle, two ProfilerStep events",['t5.json'],0.030,{'bubble':0.003,'comm':0.004,'data':0.001,'cpu':0.002})
# 6 straggler: rank1 computes 20% slower; rank0 waits in its reduce-scatter
F,B=mb(False); plan=F+B+[('coll','bwd',2)]
build(plan,'r1.json',comp_scale=1.2)
slow=sum(u for k,_,u in plan if k!='coll')*0.2/1000
build(plan,'r0.json',coll_extra=slow*1000)
show("6 two ranks, rank1 20% slower",['r0.json','r1.json'],0.030,{'straggler':round(slow,4),'comm':0.002})
# 7 selective recompute of core_attn: flash forward kernel re-launched inside backward
F=[('gemm','fwd',10),('attn','fwd',2),('elt','fwd',1)]; B=[('attn','rec',2),('gemm','bwd',20),('elt','bwd',3)]
build(F+F+B+F+B+F+B+B,'t7.json'); show("7 m=4 selective (attention forward replayed)",['t7.json'],0.120,{'recompute':0.008})
print("all checks passed")
