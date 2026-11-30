R = 0x1000
def add3(a, b, c):
    return a + b + c
def clamp(x):
    if x >= 10:
        return 10
    return x
def firstbig(n):
    i = 0
    while True:
        if i >= n:
            return i
        i += 1
def main():
    mem32[R] = add3(1, 2, 3) + add3(4, 5, 6)
    mem32[R + 4] = add3(add3(1, 2, 3), 10, add3(1, 1, 1))
    mem32[R + 8] = clamp(25)
    mem32[R + 12] = clamp(7)
    x = add3(1, 1, 1)
    x += add3(2, 2, 2)
    mem32[R + 16] = x
    if clamp(3) <= 3:
        mem32[R + 20] = 111
    if clamp(50) >= 11:
        mem32[R + 24] = 222
    else:
        mem32[R + 24] = 333
    mem32[R + 28] = firstbig(5) + mcycle()
    