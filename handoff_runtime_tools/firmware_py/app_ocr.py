# app_ocr.py - may chu thu post_ocr qua UART: cmd 3 = logits int8 [64][2][30] (3840 byte) -> chuoi.
# Bien dich: python py2bin.py uart_proto.py post_ops.py app_ocr.py -o out\app_ocr.bin
def main():
    uart_init()
    while True:
        if recv_packet(BUF) == 0:
            cmd = mem8[BUF]
            if cmd == 3:
                if mem32[BUF + 4] == 3840:
                    n = post_ocr(BUF + 8, TXB + 8)
                    mem8[TXB] = 0x83
                    mem32[TXB + 4] = n
                else:
                    mem8[TXB] = 0xEE
                    mem32[TXB + 4] = 0
                send_packet(TXB)
            else:
                mem8[BUF] = cmd + 1
                send_packet(BUF)
        else:
            mem8[BUF] = 0xEE
            mem32[BUF + 4] = 0
            send_packet(BUF)