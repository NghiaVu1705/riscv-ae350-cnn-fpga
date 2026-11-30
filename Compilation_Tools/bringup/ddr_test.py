GPIO = 0xF0700000
DIR = GPIO + 0x28      # hướng: 1 = output
CLR = GPIO + 0x2C      # ghi 1 vào bit nào thì chân đó xuống mức thấp
SET = GPIO + 0x30      # ghi 1 vào bit nào thì chân đó lên mức cao
DDR = 0x00100000
N = 65536              # 65536 từ x 4 byte = 256 KB

def main():
    mem32[DIR] = 7
    mem32[SET] = 7             # tắt hết LED (README ghi LED active-LOW)
    bad = 0
    for i in range(N):
        mem32[DDR + (i << 2)] = i ^ 0x5A5A5A5A
    for i in range(N):
        if mem32[DDR + (i << 2)] != (i ^ 0x5A5A5A5A):
            bad += 1
    if bad == 0:
        mem32[CLR] = 2         # LED1 sáng: DDR3 đúng
    else:
        mem32[CLR] = 4         # LED2 sáng: có lỗi bit
    while True:
        pass