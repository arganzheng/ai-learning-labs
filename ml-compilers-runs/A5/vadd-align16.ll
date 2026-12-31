target triple = "nvptx64-nvidia-cuda"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()

define ptx_kernel void @vadd4(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, i32 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %i0 = mul i32 %bid, %bdim
  %i = add i32 %i0, %tid
  %cmp = icmp slt i32 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %idx = sext i32 %i to i64
  %pa = getelementptr inbounds <4 x float>, ptr addrspace(1) %a, i64 %idx
  %pb = getelementptr inbounds <4 x float>, ptr addrspace(1) %b, i64 %idx
  %pc = getelementptr inbounds <4 x float>, ptr addrspace(1) %c, i64 %idx
  %va = load <4 x float>, ptr addrspace(1) %pa, align 16
  %vb = load <4 x float>, ptr addrspace(1) %pb, align 16
  %s = fadd <4 x float> %va, %vb
  store <4 x float> %s, ptr addrspace(1) %pc, align 16
  br label %exit
exit:
  ret void
}
