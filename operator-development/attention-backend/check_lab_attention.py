"""没有 GPU 时核对 vllm_lab_attention.py：登记、能力检查、每一步走哪条路、结果对不对。

用法：python check_lab_attention.py <vLLM v0.35.0 源码目录>（只要源码，不用安装 vLLM）

backend.py、registry.py、triton_attn.py、kv_cache_interface.py 等用 vLLM 的真实源码，其余 vllm 子模块用占位对象；
两个 Triton kernel 和写入 kernel 换成 PyTorch 的 CPU 实现。所以它核对的是接法，不是 kernel 本身
（kernel 由 triton_paged_decode.py 自己对拍）。
"""
import contextlib, importlib.machinery, importlib.util, inspect, io, os, sys, types
from unittest.mock import MagicMock
import torch
V=os.path.join(os.path.abspath(sys.argv[1]),''); LAB=os.path.dirname(os.path.abspath(__file__))
REAL={'vllm.v1.attention.backend','vllm.v1.attention.backends.registry','vllm.v1.attention.backends.triton_attn','vllm.v1.kv_cache_interface','vllm.v1.kv_cache_layout','vllm.utils.math_utils'}
class M(MagicMock):
    __path__=[]
class F:
    def find_spec(s,n,path=None,target=None):
        if n in REAL: return importlib.util.spec_from_file_location(n,V+n.replace('.','/')+'.py')
        if n.split('.')[0]=='vllm': return importlib.machinery.ModuleSpec(n,s,is_package=True)
    def create_module(s,spec): m=M(name=spec.name); m.__spec__=spec; return m
    def exec_module(s,m): pass
sys.meta_path.insert(0,F())
import vllm.logger; vllm.logger.init_logger=lambda n:MagicMock()
import vllm.platforms as pf; P=pf.current_platform; P.is_cuda.return_value=True; P.is_rocm.return_value=False; P.is_xpu.return_value=False
P.fp8_dtype.return_value=torch.float8_e4m3fn; P.is_device_capability.return_value=False
import vllm.envs as envs; envs.VLLM_TRITON_USE_TD=None
import vllm.utils.torch_utils as tu; tu.get_dtype_size=lambda d: torch.empty(0,dtype=d).element_size()
import vllm.utils.import_utils as iu
def rq(q): m,_,c=q.rpartition('.'); return getattr(importlib.import_module(m),c)
iu.resolve_obj_by_qualname=rq
import vllm.distributed.parallel_state as ps; ps.get_dcp_world_size_and_rank=lambda *a:(1,0); ps.get_pcp_group.side_effect=AssertionError
import vllm.config as vc; vc.get_current_vllm_config_or_none.return_value=None
import vllm.config.cache as cc; cc.get_kv_cache_dtype_handler.return_value=None
sys.path.insert(0,LAB)
with contextlib.redirect_stdout(io.StringIO()): import paged_attention as R
calls=[]
def ref(q,k,v,bt,qsl,sl,scale): return R.paged_attention(q.float(),k.float(),v.float(),bt.long(),qsl.long(),sl.long(),scale)
m=types.ModuleType('triton_paged_decode')
def dec(query,key_cache,value_cache,block_table,seq_lens,scale,out=None):
    n=query.shape[0]; assert key_cache.stride(3)==1 and out is not None and out.shape==query.shape
    calls.append('LAB'); o=torch.zeros_like(query)
    for r in range(n):
        if seq_lens[r]>0: o[r:r+1]=ref(query[r:r+1],key_cache,value_cache,block_table[r:r+1],torch.tensor([0,1]),seq_lens[r:r+1],scale).to(o.dtype)
    out.copy_(o); return out
m.paged_decode_triton=dec; sys.modules['triton_paged_decode']=m
import vllm.v1.attention.backends.triton_attn as T
def uni(q,k,v,out,cu_seqlens_q,seqused_k,block_table,softmax_scale,**kw): calls.append('TRITON_ATTN'); out.copy_(ref(q,k,v,block_table,cu_seqlens_q,seqused_k,softmax_scale))
T.unified_attention=uni
def wr(key,value,kc,vc,slots,*a):
    n=slots.shape[0]; ok=slots>=0; s=slots[ok]; B=kc.shape[1]; kc[s//B,s%B]=key[:n][ok]; vc[s//B,s%B]=value[:n][ok]
T.triton_reshape_and_cache_flash=wr
from vllm.v1.attention.backends.registry import AttentionBackendEnum
import vllm_lab_attention as L; L.register()
B=AttentionBackendEnum['LAB_ATTN'].get_class(); assert B is L.LabAttentionBackend
print('== 登记 ==')
print('LAB_ATTN ->',AttentionBackendEnum['LAB_ATTN'].get_path())
assert AttentionBackendEnum[B.get_name()].name=='LAB_ATTN'
base=dict(head_size=128,dtype=torch.bfloat16,kv_cache_dtype='auto',block_size=None,use_mla=False,has_sink=False,use_sparse=False,use_mm_prefix=False,use_per_head_quant_scales=False,device_capability=(9,0),attn_type='decoder')
print('== 能力检查 ==')
for name,d in (('Llama 3 8B',{}),('滑动窗口',{'has_sliding_window':True}),('fp8 的 KV',{'kv_cache_dtype':'fp8'}),('head 96 维',{'head_size':96}),('非因果',{'use_non_causal':True})):
    print(f"{name}: {B.validate_configuration(**{**base,**d}) or '合格'}")
for d in ({'use_mm_prefix':True},{'has_sink':True},{'attn_type':'encoder'}): assert B.validate_configuration(**{**base,**d})
print('CUDA Graph 级别:',L.LabAttentionMetadataBuilder.get_cudagraph_support(None,None).name)
assert not inspect.isabstract(L.LabAttentionImpl) and not inspect.isabstract(L.LabAttentionMetadataBuilder)
print('== 三步，和连续历史上的参考实现比 ==')
# 5 个请求：R1–R4 先 prefill；R0 进来，与 R1–R4 的 decode 混在一批；最后 5 个请求各 1 个 token，补齐到 8
torch.manual_seed(0); Hq,Hk,D,N,NB=4,2,32,4,9
impl=B.get_impl_cls()(Hq,D,D**-0.5,Hk,None,None,'auto',None,'decoder',None)
kv=torch.randn(NB,N,Hk,2*D).permute(0,2,1,3)      # LBNHC，逻辑形状 [B,H,N,2D]
layer=types.SimpleNamespace(_k_scale=torch.ones(1),_v_scale=torch.ones(1),_q_scale=torch.ones(1))
bt=torch.zeros(5,2,dtype=torch.int32); hist={r:([],[]) for r in range(5)}; done=[0]*5
def step(name,reqs,ql,pad=None):
    n=sum(ql); T_=pad or n; NR=pad or len(reqs); q=torch.randn(T_,Hq,D); k=torch.randn(T_,Hk,D); v=torch.randn(T_,Hk,D)
    qsl=torch.tensor([0]+[sum(ql[:i+1]) for i in range(len(ql))]+[n]*(NR-len(reqs))); sl=torch.zeros(NR,dtype=torch.int32); tab=torch.zeros(NR,2,dtype=torch.int32); slots=torch.full((T_,),-1); want=torch.zeros(T_,Hq,D)
    for i,r in enumerate(reqs):
        a=int(qsl[i]); tab[i]=bt[r]
        for j in range(ql[i]): p=done[r]+j; slots[a+j]=int(bt[r,p//N])*N+p%N
        hist[r][0].append(k[a:a+ql[i]]); hist[r][1].append(v[a:a+ql[i]]); ctx=done[r]; done[r]+=ql[i]; sl[i]=done[r]
        want[a:a+ql[i]]=R.reference_attention(q[a:a+ql[i]],torch.cat(hist[r][0]),torch.cat(hist[r][1]),D**-0.5,ctx)
    md=types.SimpleNamespace(num_actual_tokens=T_ if pad else n,max_query_len=max(ql),query_start_loc=qsl,max_seq_len=max(done),seq_lens=sl,block_table=tab,seq_threshold_3D=0,num_par_softmax_segments=0,softmax_segm_output=None,softmax_segm_max=None,softmax_segm_expsum=None,causal=True,mm_prefix_range_tensor=None,rswa_prefix_lens=None,rswa_window=None)
    out=torch.full((T_,Hq,D),float('nan')); impl.do_kv_cache_update(layer,k,v,kv,slots); impl.forward(layer,q,k,v,kv,md,out)
    err=(out-want).abs().max(); print(f'{name}: 走 {calls[-1]}，最大误差={err:.2e}'); assert err<1e-5
bt[1]=torch.tensor([3,1]); bt[2,0],bt[3,0],bt[4,0]=4,5,7
step('prefill（R1–R4）',[1,2,3,4],[6,3,4,1]); bt[3,1]=6; bt[0,0]=2
step('混合批（R0 prefill 3 个，R1–R4 各 1 个）',[1,2,3,4,0],[1,1,1,1,3]); bt[2,1]=8
step('纯 decode，5 个请求补齐到 8',[1,2,3,4,0],[1]*5,pad=8)
assert impl.forward(layer,None,None,None,None,None,torch.ones(2,2)).sum()==0   # 显存 profiling 的试跑
print('== 选择器不查的两项，由 impl 拦下 ==')
for name,a in (('ALiBi',([1.,2.,3.,4.],None)),('logits soft cap',(None,30.0))):
    try: B.get_impl_cls()(Hq,D,1.,Hk,a[0],None,'auto',a[1],'decoder',None); raise SystemExit(name+' 没拦住')
    except ValueError as e: print(f'{name}: ValueError: {e}')
