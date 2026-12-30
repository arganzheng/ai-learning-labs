import subprocess
import sys
import threading
import time

import gil


def ticks_during(f):
    """f() 运行的这段时间里，另一个 Python 线程往前走了几步"""
    ticks, stop = 0, False

    def ticker():
        nonlocal ticks
        while not stop:
            ticks += 1
            time.sleep(0.01)

    t = threading.Thread(target=ticker)
    t.start()
    time.sleep(0.05)
    before = ticks
    f()
    after = ticks
    stop = True
    t.join()
    return after - before


held, released = ticks_during(gil.hold), ticks_during(gil.release)
print("the other thread moved while computing: hold =", held > 1, " release =", released > 1)
print("ticks:", held, released, file=sys.stderr)
gil.call_from_thread(print)

r = subprocess.run([sys.executable, "-c", "import gil; gil.bad([])"], capture_output=True, text=True)
print("bad: exit code", r.returncode)
print(r.stderr, file=sys.stderr)
