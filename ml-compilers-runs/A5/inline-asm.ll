target triple = "nvptx64-nvidia-cuda"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64"

define ptx_kernel void @lane_shuffle(ptr addrspace(1) %out) {
entry:
  %lid = call i32 asm sideeffect "mov.u32 $0, %laneid;", "=r"()
  %x = call i32 asm "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r"(i32 %lid, i32 16)
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %dest = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %tid
  store i32 %x, ptr addrspace(1) %dest, align 4
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
