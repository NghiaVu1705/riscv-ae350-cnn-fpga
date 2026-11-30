# Thu lenh nhan/chia (M-extension) va cac ham co dau tren board AE350.
# LED1 sang = moi phep tinh dung. LED2 sang = co phep tinh sai.
# Khong LED nao sang (sau khi nap) = CPU gap lenh khong ho tro va treo.
GPIO = 0xF0700000
DIR = GPIO + 0x28
CLR = GPIO + 0x2C
SET = GPIO + 0x30
SCR = 0x00200000

def main():
    mem32[DIR] = 15
    mem32[SET] = 15
    err = 0
    x = 12345
    y = 77
    if x * y != 950565:
        err = 1
    if x // y != 160:
        err = 1
    if x % y != 25:
        err = 1
    if sdiv(-100, 7) != -14:
        err = 1
    if srem(-100, 7) != -2:
        err = 1
    if sra(-64, 3) != -8:
        err = 1
    if mulh(-3, 0x40000000) != -1:
        err = 1
    if not slt(-1, 1):
        err = 1
    mem8[SCR] = 0xF0
    mem16[SCR + 2] = 0x8001
    if mem8s[SCR] != -16:
        err = 1
    if mem16s[SCR + 2] != -32767:
        err = 1
    if mem16[SCR + 2] != 0x8001:
        err = 1
    if err == 0:
        mem32[CLR] = 1
    else:
        mem32[CLR] = 2
    while True:
        pass