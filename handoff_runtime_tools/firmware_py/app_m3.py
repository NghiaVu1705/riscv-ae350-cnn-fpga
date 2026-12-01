# app_m3.py - May chu thu Moc 3 (cnn_runtime) qua UART2. Bien dich:
#   python py2bin.py uart_proto.py cnn_runtime.py app_m3.py -o out\app_m3.bin
# Luu y: giu MAXLEN = 0x40000 (256 KB) trong uart_proto.py de LOAD_MODEL nhan duoc ocr.bin (~174 KB);
# khi trien khai thuc te, model.bin dat san tren Flash (0x800000, 0x900000) theo MEMORY_MAP.md.
# 0x40 LOAD_MODEL : model.bin (<= 256 KB)                -> 0xC0: n_layers(4) + in_B(4) + out_B(4) + crc16(2) + ok(1)
# 0x41 RUN_MODEL  : backend(4) + input_i8 (in_B)         -> 0xC1: rc(4) + dt_us(4) + out_B(4) + crc16(2) + out_i8[out_B]
# 0x42 FPGA_INFO  : (rong)                               -> 0xC2: present(4) + version(4)
MODEL_BUF = 0x00200000
PING_BUF = 0x00130000
PONG_BUF = 0x00140000
OUT_BUF = 0x00160000

def send_err():
    mem8[TXB] = 0xEE
    mem32[TXB + 4] = 0
    send_packet(TXB)

def send_run_reply(rc, dt_us, out_b, crc):
    total = 14 + out_b
    uart_putc(0xAA)
    uart_putc(0x55)
    c = send_byte_crc(0xFFFF, 0xC1)
    for k in range(4):
        c = send_byte_crc(c, (total >> (k << 3)) & 0xFF)
    for k in range(4):
        c = send_byte_crc(c, (rc >> (k << 3)) & 0xFF)
    for k in range(4):
        c = send_byte_crc(c, (dt_us >> (k << 3)) & 0xFF)
    for k in range(4):
        c = send_byte_crc(c, (out_b >> (k << 3)) & 0xFF)
    c = send_byte_crc(c, crc & 0xFF)
    c = send_byte_crc(c, (crc >> 8) & 0xFF)
    for i in range(out_b):
        c = send_byte_crc(c, mem8[OUT_BUF + i])
    uart_putc(c & 0xFF)
    uart_putc(c >> 8)

def main():
    uart_init()
    model_sz = 0
    while True:
        if recv_packet(BUF) == 0:
            cmd = mem8[BUF]
            n = mem32[BUF + 4]
            if cmd == 0x40:
                if n >= 32:
                    for i in range(n):
                        mem8[MODEL_BUF + i] = mem8[IMG + i]
                    ok = cnn_valid(MODEL_BUF)
                    if ok != 0:
                        model_sz = n
                        nl = cnn_n_layers(MODEL_BUF)
                        inb = cnn_in_bytes(MODEL_BUF)
                        outb = cnn_out_bytes(MODEL_BUF)
                    else:
                        model_sz = 0
                        nl = 0
                        inb = 0
                        outb = 0
                    crc = crc16_buf(MODEL_BUF, n)
                    mem8[TXB] = 0xC0
                    mem32[TXB + 4] = 15
                    mem32[TXB + 8] = nl
                    mem32[TXB + 12] = inb
                    mem32[TXB + 16] = outb
                    mem16[TXB + 20] = crc
                    mem8[TXB + 22] = ok
                    send_packet(TXB)
                else:
                    send_err()
            elif cmd == 0x41:
                if model_sz > 0 and n >= 4:
                    inb = cnn_in_bytes(MODEL_BUF)
                    if n == 4 + inb:
                        backend = mem32[IMG]
                        t0 = ticks_us()
                        rc = cnn_run(MODEL_BUF, IMG + 4, PING_BUF, PONG_BUF, OUT_BUF, backend)
                        dt_us = ticks_us() - t0
                        outb = cnn_out_bytes(MODEL_BUF)
                        crc = crc16_buf(OUT_BUF, outb)
                        send_run_reply(rc, dt_us, outb, crc)
                    else:
                        send_err()
                else:
                    send_err()
            elif cmd == 0x42:
                mem8[TXB] = 0xC2
                mem32[TXB + 4] = 8
                mem32[TXB + 8] = cnn_fpga_present()
                mem32[TXB + 12] = mem32[CNN_VERSION]
                send_packet(TXB)
            else:
                mem8[BUF] = cmd + 1
                send_packet(BUF)
        else:
            send_err()
