UART = 0xF0300000
def main():
    x = mem32[UART + 0x14]
    t = mcycle()
    mem32[0xF0700000] = x + t