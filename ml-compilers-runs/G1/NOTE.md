# G1 — P12 TensorIR matmul + ReLU
Built chapter 3's unchanged 128×128 float32 PrimFunc with tvm.tirx.build, the s_tir pipeline and target=llvm; called it on CPU using seed-0 NumPy inputs.
All 16,384 elements passed against np.maximum(A @ B, 0) at rtol=1e-5, atol=1e-5; max absolute difference 1.33514404e-05, with 8,251 zero outputs.
The output matches P12's matmul + ReLU semantics. No scheduling or timing measurements were used.
