GPIO = 0xF0700000
DIR = GPIO + 0x28
CLR = GPIO + 0x2C
SET = GPIO + 0x30
DLM = 0xA0201000
DDR = 0x00100000
PAT = 0x5A5AA5A5

def main():
    mem32[DIR] = 15
    mem32[SET] = 15            # tắt hết LED
    mem32[DLM] = PAT
    if mem32[DLM] == PAT:
        mem32[CLR] = 2         # LED1 sáng: bộ nhớ trong chip đúng
    mem32[CLR] = 4             # LED2 sáng: đang thử DDR3
    mem32[DDR] = PAT
    value = mem32[DDR]
    mem32[SET] = 4             # LED2 tắt: DDR3 đã trả lời (không treo)
    if value == PAT:
        mem32[CLR] = 8         # LED3 sáng: DDR3 đọc đúng
    while True:
        pass