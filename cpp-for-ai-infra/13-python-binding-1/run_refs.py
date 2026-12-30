import sys
import refs

refs.walk()
a, b = refs.fine(), refs.leaky()
# getrefcount 自己的参数也算一个，所以正常是 2
print("fine:", sys.getrefcount(a), " leaky:", sys.getrefcount(b))
