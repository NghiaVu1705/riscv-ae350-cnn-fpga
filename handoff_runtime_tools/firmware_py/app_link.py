# app_link.py - may chu goi nhi phan (thay proto.py): echo, cmd 1 = CRC16 tren DDR3, cmd 2 = doc mcycle.
# Bien dich: python py2bin.py uart_proto.py app_link.py -o out\fw.bin
def main():
    uart_init()
    while True:
        if recv_packet(BUF) == 0:
            cmd = mem8[BUF]
            if cmd == 1:
                n = mem32[BUF + 4]
                t0 = mcycle()
                crc = crc16_buf(BUF + 8, n)
                dt = mcycle() - t0
                mem8[TXB] = 0x81
                mem32[TXB + 4] = 6
                mem8[TXB + 8] = crc & 0xFF
                mem8[TXB + 9] = crc >> 8
                mem8[TXB + 10] = dt & 0xFF
                mem8[TXB + 11] = (dt >> 8) & 0xFF
                mem8[TXB + 12] = (dt >> 16) & 0xFF
                mem8[TXB + 13] = (dt >> 24) & 0xFF
                send_packet(TXB)
            elif cmd == 2:
                hi = mcycleh()
                lo = mcycle()
                hi2 = mcycleh()
                if hi2 != hi:
                    lo = mcycle()
                    hi = hi2
                mem8[TXB] = 0x82
                mem32[TXB + 4] = 8
                mem32[TXB + 8] = lo
                mem32[TXB + 12] = hi
                send_packet(TXB)
            else:
                mem8[BUF] = cmd + 1
                send_packet(BUF)
        else:
            mem8[BUF] = 0xEE
            mem32[BUF + 4] = 0
            send_packet(BUF)