# https://arganzheng.life/performance-diagnosis-bounds-and-elimination.html
import statistics, time, torch
n = 8192
for d in range(torch.cuda.device_count()):
    a = torch.randn(n, n, device=f"cuda:{d}", dtype=torch.bfloat16)
    ts = []
    for _ in range(200):
        torch.cuda.synchronize(d); t = time.perf_counter()
        a @ a
        torch.cuda.synchronize(d); ts.append(time.perf_counter() - t)
    m = statistics.median(ts[50:])        # 前 50 次用来升温、升频
    print(f"cuda:{d} {m*1e3:.2f} ms, {2*n**3/m/1e12:.0f} TFLOPS")
