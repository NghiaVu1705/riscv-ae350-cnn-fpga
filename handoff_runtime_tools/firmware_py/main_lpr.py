# main_lpr.py - Chuong trinh LPR hoan chinh tren AE350 (Moc 4).
# Luong: khung 320x240 -> img_ops -> Det -> post_det -> crop ROI -> OCR -> post_ocr -> UART2.
# Bien dich:
#   python py2bin.py uart_proto.py img_ops.py post_ops.py det_ops.py cnn_runtime.py main_lpr.py -o out\main_lpr.bin
# Giao thuc UART2:
#   0x50 LOAD_DET : model_det.bin (<= 256 KB)          -> 0xD0: n_layers(4) + in_B(4) + out_B(4) + crc16(2) + ok(1)
#   0x51 LOAD_OCR : model_ocr.bin (<= 256 KB)          -> 0xD1: n_layers(4) + in_B(4) + out_B(4) + crc16(2) + ok(1)
#   0x52 LOAD_LUT : LUT post_det (2560 B)              -> 0xD2: crc16(2)
#   0x53 RUN_LPR  : backend(4) + kmax(2) + pad(2) + frame 320x240 u8 (76800 B)
#                 -> 0xD3: rc(4) + t_pre_us(4) + t_det_us(4) + t_ocr_us(4) + t_post_us(4) + t_tot_us(4) + k(2)
#                          + k * [score(2) + x0(2) + y0(2) + x1(2) + y1(2) + slen(1) + ascii[slen]]
#   0x54 FLASH_INIT: thu nap model tu Flash XIP (0x80200000 / 0x80300000) -> 0xD4: det_ok(1) + ocr_ok(1)
DET_MODEL = 0x00200000
OCR_MODEL = 0x00300000
FLASH_DET_XIP = 0x80200000
FLASH_OCR_XIP = 0x80300000
PING_BUF = 0x00130000
PONG_BUF = 0x00140000
DET_OUT_BUF = 0x00160000
DET_RES_BUF = 0x00160400
BOX_F_BUF = 0x00160500
TXT_BUF = 0x00160600
OCR_OUT_BUF = 0x00161000
DET_LUT = 0x00170000

def send_err():
    mem8[TXB] = 0xEE
    mem32[TXB + 4] = 0
    send_packet(TXB)

def put_u16(addr, v):
    mem8[addr] = v & 0xFF
    mem8[addr + 1] = (v >> 8) & 0xFF

def copy_bytes(src, dst, n):
    for i in range(n):
        mem8[dst + i] = mem8[src + i]

def handle_load_model(resp_cmd, dst_addr, n):
    if n < 32:
        send_err()
        return 0
    copy_bytes(IMG, dst_addr, n)
    ok = cnn_valid(dst_addr)
    if ok != 0:
        nl = cnn_n_layers(dst_addr)
        inb = cnn_in_bytes(dst_addr)
        outb = cnn_out_bytes(dst_addr)
    else:
        nl = 0
        inb = 0
        outb = 0
    crc = crc16_buf(dst_addr, n)
    mem8[TXB] = resp_cmd
    mem32[TXB + 4] = 15
    mem32[TXB + 8] = nl
    mem32[TXB + 12] = inb
    mem32[TXB + 16] = outb
    mem16[TXB + 20] = crc
    mem8[TXB + 22] = ok
    send_packet(TXB)
    return ok

def run_lpr_frame(det_ptr, ocr_ptr, backend, kmax, pad):
    t_start = ticks_us()
    frame = IMG + 8
    det_mode = mem32[det_ptr + 28]

    t0 = ticks_us()
    resize_area(frame, FRAME_W, FRAME_W, FRAME_H, DET_IN, DET_W, DET_H, det_mode)
    t_pre = ticks_us() - t0

    t0 = ticks_us()
    rc = cnn_run(det_ptr, DET_IN, PING_BUF, PONG_BUF, DET_OUT_BUF, backend)
    t_det = ticks_us() - t0
    if rc != 0:
        mem32[TXB + 8] = rc
        mem32[TXB + 12] = t_pre
        mem32[TXB + 16] = t_det
        mem32[TXB + 20] = 0
        mem32[TXB + 24] = 0
        mem32[TXB + 28] = ticks_us() - t_start
        mem16[TXB + 32] = 0
        return 26

    t0 = ticks_us()
    k = post_det(DET_LUT, DET_OUT_BUF, DET_RES_BUF, kmax)
    t_post = ticks_us() - t0

    t_ocr = 0
    pos = TXB + 34
    for i in range(k):
        bx = DET_RES_BUF + 2 + i * 10
        box_to_frame(bx, BOX_F_BUF)
        fx0 = mem16[BOX_F_BUF]
        fy0 = mem16[BOX_F_BUF + 2]
        fx1 = mem16[BOX_F_BUF + 4]
        fy1 = mem16[BOX_F_BUF + 6]

        t0 = ticks_us()
        ok_crop = crop_and_resize_ocr(frame, fx0, fy0, fx1, fy1, pad, OCR_IN)
        t_pre += ticks_us() - t0

        slen = 0
        if ok_crop != 0:
            t0 = ticks_us()
            rc2 = cnn_run(ocr_ptr, OCR_IN, PING_BUF, PONG_BUF, OCR_OUT_BUF, backend)
            t_ocr += ticks_us() - t0
            if rc2 != 0:
                rc = rc2
            else:
                t0 = ticks_us()
                slen = post_ocr(OCR_OUT_BUF, TXT_BUF)
                t_post += ticks_us() - t0

        put_u16(pos, mem16[bx])
        put_u16(pos + 2, fx0)
        put_u16(pos + 4, fy0)
        put_u16(pos + 6, fx1)
        put_u16(pos + 8, fy1)
        mem8[pos + 10] = slen & 0xFF
        pos += 11
        for j in range(slen):
            mem8[pos + j] = mem8[TXT_BUF + j]
        pos += slen

    t_tot = ticks_us() - t_start
    mem32[TXB + 8] = rc
    mem32[TXB + 12] = t_pre
    mem32[TXB + 16] = t_det
    mem32[TXB + 20] = t_ocr
    mem32[TXB + 24] = t_post
    mem32[TXB + 28] = t_tot
    mem16[TXB + 32] = k
    return pos - (TXB + 8)

def main():
    uart_init()
    det_ptr = 0
    ocr_ptr = 0
    lut_ok = 0
    while True:
        if recv_packet(BUF) == 0:
            cmd = mem8[BUF]
            n = mem32[BUF + 4]
            if cmd == 0x50:
                if handle_load_model(0xD0, DET_MODEL, n) != 0:
                    det_ptr = DET_MODEL
            elif cmd == 0x51:
                if handle_load_model(0xD1, OCR_MODEL, n) != 0:
                    ocr_ptr = OCR_MODEL
            elif cmd == 0x52:
                if n == 2560:
                    copy_bytes(IMG, DET_LUT, 2560)
                    lut_ok = 1
                    mem8[TXB] = 0xD2
                    mem32[TXB + 4] = 2
                    mem16[TXB + 8] = crc16_buf(DET_LUT, 2560)
                    send_packet(TXB)
                else:
                    send_err()
            elif cmd == 0x53:
                if n == 76808 and det_ptr != 0 and ocr_ptr != 0 and lut_ok != 0:
                    backend = mem32[IMG]
                    kmax = mem16[IMG + 4]
                    pad = mem16[IMG + 6]
                    if kmax == 0 or kmax > 4:
                        kmax = 4
                    plen = run_lpr_frame(det_ptr, ocr_ptr, backend, kmax, pad)
                    mem8[TXB] = 0xD3
                    mem32[TXB + 4] = plen
                    send_packet(TXB)
                else:
                    send_err()
            elif cmd == 0x54:
                d_ok = cnn_valid(FLASH_DET_XIP)
                o_ok = cnn_valid(FLASH_OCR_XIP)
                if d_ok != 0:
                    det_ptr = FLASH_DET_XIP
                if o_ok != 0:
                    ocr_ptr = FLASH_OCR_XIP
                mem8[TXB] = 0xD4
                mem32[TXB + 4] = 2
                mem8[TXB + 8] = d_ok
                mem8[TXB + 9] = o_ok
                send_packet(TXB)
            else:
                mem8[BUF] = cmd + 1
                send_packet(BUF)
        else:
            send_err()
