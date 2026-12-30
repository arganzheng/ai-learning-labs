import convert

print(convert.twice((3, 4)))
for f in (lambda: convert.twice([3, 4]), lambda: convert.at(9), convert.fail):
    try:
        f()
    except Exception as e:
        print(type(e).__name__ + ":", e)
print(convert.kind(1), convert.kind(1.5))
