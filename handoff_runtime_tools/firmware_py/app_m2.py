# app_m2.py - may chu thu Moc 2 qua UART. Bien dich:
#   python py2bin.py uart_proto.py img_ops.py post_ops.py det_ops.py app_m2.py -o out\app_m2.bin
# 0x30 PREP    : khung 320x240 (76800 B) + 6 x u16 (x0,y0,x1,y1,pad,mode) -> 0xB0: crc DET_IN(2) crc OCR_IN(2) chu ky resize(4) chu ky crop(4) ok(1)
# 0x31 POST_OCR: logits int8 [64][2][30] (3840 B)                           -> 0xB1: chu ky(4) + chuoi ASCII
# 0x32 POST_DET: LUT (2560 B) + logits int8 [5][8][10] (400 B)              -> 0xB2: chu ky(4) + so box(2) + K x 10 B + K x 8 B (toa do khung 320x240)
# 0x33 RGB565  : w*h*2 byte RGB565 LE + 2 x u16 (w, h)                    -> 0xB3: chu ky(4) + crc GRAY(2)
# 0x04 READ    : addr(4) + n(4)                                             -> 0x84: n byte bo nho (toi da den 0x00800000)
def send_mem(cmd, addr, n):
    uart_putc(0xAA)
    uart_putc(0x55)
    crc = send_byte_crc(0xFFFF, cmd)
    for k in range(4):
        crc = send_byte_crc(crc, (n >> (k << 3)) & 0xFF)
    for i in range(n):
        crc = send_byte_crc(crc, mem8[addr + i])
    uart_putc(crc & 0xFF)
    uart_putc(crc >> 8)

def send_err():
    mem8[TXB] = 0xEE
    mem32[TXB + 4] = 0
    send_packet(TXB)

def main():
    uart_init()
    while True:
        if recv_packet(BUF) == 0:
            cmd = mem8[BUF]
            n = mem32[BUF + 4]
            if cmd == 0x30:
                if n == 76812:
                    x0 = mem16[IMG + 76800]
                    y0 = mem16[IMG + 76802]
                    x1 = mem16[IMG + 76804]
                    y1 = mem16[IMG + 76806]
                    pad = mem16[IMG + 76808]
                    mode = mem16[IMG + 76810]
                    t0 = mcycle()
                    resize_area(IMG, FRAME_W, FRAME_W, FRAME_H, DET_IN, DET_W, DET_H, mode)
                    t1 = mcycle()
                    ok = crop_and_resize_ocr(IMG, x0, y0, x1, y1, pad, OCR_IN)
                    t2 = mcycle()
                    mem16[TXB + 8] = crc16_buf(DET_IN, 20480)
                    mem16[TXB + 10] = crc16_buf(OCR_IN, 7680)
                    mem32[TXB + 12] = t1 - t0
                    mem32[TXB + 16] = t2 - t1
                    mem8[TXB + 20] = ok
                    mem8[TXB] = 0xB0
                    mem32[TXB + 4] = 13
                    send_packet(TXB)
                else:
                    send_err()
            elif cmd == 0x31:
                if n == 3840:
                    t0 = mcycle()
                    k = post_ocr(IMG, TXB + 12)
                    dt = mcycle() - t0
                    mem8[TXB] = 0xB1
                    mem32[TXB + 4] = 4 + k
                    mem32[TXB + 8] = dt
                    send_packet(TXB)
                else:
                    send_err()
            elif cmd == 0x32:
                if n == 2960:
                    t0 = mcycle()
                    k = post_det(IMG, IMG + 2560, TXB + 12, 4)
                    dt = mcycle() - t0
                    for i in range(k):
                        box_to_frame(TXB + 14 + i * 10, TXB + 14 + k * 10 + i * 8)
                    mem8[TXB] = 0xB2
                    mem32[TXB + 4] = 6 + k * 18
                    mem32[TXB + 8] = dt
                    send_packet(TXB)
                else:
                    send_err()
            elif cmd == 0x33:
                if n >= 4:
                    w = mem16[IMG + n - 4]
                    h = mem16[IMG + n - 2]
                    npix = w * h
                    if w > 0 and h > 0 and n == 4 + (npix << 1) and npix <= 131072:
                        t0 = mcycle()
                        rgb565_to_gray(IMG, TMPB, w, h)
                        dt = mcycle() - t0
                        mem32[TXB + 8] = dt
                        mem16[TXB + 12] = crc16_buf(TMPB, npix)
                        mem8[TXB] = 0xB3
                        mem32[TXB + 4] = 6
                        send_packet(TXB)
                    else:
                        send_err()
                else:
                    send_err()
            elif cmd == 0x04:
                ad = mem32[IMG]
                cnt = mem32[IMG + 4]
                if n == 8 and ad + cnt <= 0x00800000:
                    send_mem(0x84, ad, cnt)
                else:
                    send_err()
            else:
                mem8[BUF] = cmd + 1
                send_packet(BUF)
        else:
            send_err()