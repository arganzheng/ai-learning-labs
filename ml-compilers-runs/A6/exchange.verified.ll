; ModuleID = 'exchange.ll'
source_filename = "exchange.ll"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@smem = internal addrspace(3) global [256 x float] undef, align 16

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #0

; Function Attrs: convergent nocallback nounwind
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #1

define ptx_kernel void @exchange(ptr addrspace(1) %in, ptr addrspace(1) %out) #2 {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %src = getelementptr inbounds <4 x float>, ptr addrspace(1) %in, i32 %tid
  %v = load <4 x float>, ptr addrspace(1) %src, align 16
  %ps = getelementptr inbounds <4 x float>, ptr addrspace(3) @smem, i32 %tid
  store <4 x float> %v, ptr addrspace(3) %ps, align 16
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %peer = xor i32 %tid, 1
  %pr = getelementptr inbounds <4 x float>, ptr addrspace(3) @smem, i32 %peer
  %received = load <4 x float>, ptr addrspace(3) %pr, align 16
  %dst = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i32 %tid
  store <4 x float> %received, ptr addrspace(1) %dst, align 16
  ret void
}

attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #1 = { convergent nocallback nounwind }
attributes #2 = { "nvvm.reqntid"="64" }

!nvvm.annotations = !{}
