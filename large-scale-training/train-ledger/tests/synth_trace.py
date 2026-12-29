"""合成 trace：时间单位 µs，1 个单位 = 1000 µs。CPU 线程发射 kernel，GPU 按顺序执行。"""
import json, sys
def build(plan, name, comp_scale=1.0, lag=0, coll_extra=0, step_count=1):
    """plan: list of (kind, phase, units) ; kind in gemm/attn/elt/coll/p2p/idle/loader ; phase fwd/bwd/rec"""
    ev=[]; cpu_t=0; gpu_t=0; corr=0; U=1000
    t_start=0
    bwd_open=None
    for kind,ph,u in plan:
        d=int(u*U*(comp_scale if kind in('gemm','attn','elt') else 1))
        if kind=='idle':
            gpu_t+=d; cpu_t=max(cpu_t,gpu_t-lag); continue
        if kind=='loader':
            ev.append(dict(ph='X',cat='cpu_op',name='enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__',ts=gpu_t,dur=d,pid=1,tid=1))
            gpu_t+=d; cpu_t=gpu_t; continue
        if kind=='coll': d+=int(coll_extra*U)
        corr+=1
        launch_ts=cpu_t
        if ph in('bwd','rec'):
            ev.append(dict(ph='X',cat='cpu_op',name='autograd::engine::evaluate_function: MmBackward0',ts=launch_ts,dur=5,pid=1,tid=1))
        ev.append(dict(ph='X',cat='cuda_runtime',name='cudaLaunchKernel',ts=launch_ts+1,dur=3,pid=1,tid=1,args={'correlation':corr}))
        kname={'gemm':'sm90_xmma_gemm_bf16','attn':'flash_fwd_kernel','elt':'vectorized_elementwise_kernel',
               'coll':'ncclDevKernel_ReduceScatter_Sum_bf16','p2p':'ncclDevKernel_SendRecv'}[kind]
        start=max(gpu_t,launch_ts+lag+5)
        ev.append(dict(ph='X',cat='kernel',name=kname,ts=start,dur=d,pid=0,tid=7,args={'correlation':corr}))
        gpu_t=start+d; cpu_t=launch_ts+10
    for i in range(step_count):
        ev.append(dict(ph='X',cat='user_annotation',name=f'ProfilerStep#{10+i}',ts=t_start+i*gpu_t,dur=gpu_t,pid=1,tid=1))
    json.dump({'traceEvents':ev},open(name,'w'))
    return gpu_t/1e6
def mb(recompute=False):
    p=[('gemm','fwd',10),('elt','fwd',2)]
    b=[]
    if recompute: b+= [('gemm','rec',10),('elt','rec',2)]
    b+=[('gemm','bwd',20),('elt','bwd',3)]
    return p,b
