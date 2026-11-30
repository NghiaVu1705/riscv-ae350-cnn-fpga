from machine import mem32

GPIO = 0xF0700000
DIR = GPIO + 0x28
CLR = GPIO + 0x2C
SET = GPIO + 0x30
DDR = 0x00100000

def main():
    mem32[DIR] = 7

    # Tắt tất cả LED
    mem32[SET] = 7

    # Ghi DDR3
    mem32[DDR] = 0x5A5AA5A5

    # Ghi xong: bật LED2
    mem32[CLR] = 4

    # Đọc DDR3
    value = mem32[DDR]

    if value == 0x5A5AA5A5:
        # Đọc đúng: tắt LED2, bật LED1
        mem32[SET] = 4
        mem32[CLR] = 2

    while True:
        pass