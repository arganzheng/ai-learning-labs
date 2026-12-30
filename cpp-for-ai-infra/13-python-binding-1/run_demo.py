import demo
import demo2

for m in (demo, demo2):
    print(m.__name__, m.add(2, 3))
    try:
        m.add(2, "x")
    except TypeError as e:
        print("TypeError:", e)
try:
    import wrong_name
except ImportError as e:
    print("ImportError:", str(e))
