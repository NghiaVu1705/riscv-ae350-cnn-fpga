GPIO = 0xF0700000
DIR = GPIO + 0x28
CLR = GPIO + 0x2C
SET = GPIO + 0x30

def delay(n):
    while n:
        n -= 1

def show(v):
    mem32[CLR] = 15
    mem32[SET] = v
    delay(80000000)

def main():
    mem32[DIR] = 15
    while True:
        show(15)
        show(0)
        show(1)
        show(2)
        show(4)
        show(8)