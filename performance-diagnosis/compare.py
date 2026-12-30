# https://arganzheng.life/performance-regressions-bisection-and-prevention.html
import math, statistics as st, sys

def t_quantile(p, df):
    """t 分布的分位数：数值积分加二分，不依赖第三方库。"""
    c = math.gamma((df + 1) / 2) / math.sqrt(df * math.pi) / math.gamma(df / 2)
    def cdf(x, n=2000):
        h = x / n
        f = [c * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(n + 1)]
        return 0.5 + h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))
    lo, hi = 0.0, 50.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return lo

def compare(old, new, limit=0.10, level=0.90):
    """old、new 是吞吐（越大越好）；limit 是能接受的退化。"""
    a, b = st.mean(old), st.mean(new)
    va, vb = st.variance(old) / len(old), st.variance(new) / len(new)
    df = (va + vb) ** 2 / (va**2 / (len(old) - 1) + vb**2 / (len(new) - 1))
    half = t_quantile((1 + level) / 2, df) * math.sqrt(va + vb)
    lo, hi = (b - a - half) / a, (b - a + half) / a
    verdict = "退化" if hi < -limit else "没有退化" if lo > -limit else "分不出来"
    return (b - a) / a, lo, hi, verdict

if __name__ == "__main__":
    old, new = ([float(x) for x in s.split(",")] for s in sys.argv[1:3])
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10      # 第三个参数是门槛
    d, lo, hi, verdict = compare(old, new, limit)
    print(f"{d:+.1%}  90% 区间 [{lo:+.1%}, {hi:+.1%}]  {verdict}")
    sys.exit({"没有退化": 0, "退化": 1, "分不出来": 125}[verdict])
