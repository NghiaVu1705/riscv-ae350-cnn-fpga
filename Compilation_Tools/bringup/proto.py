UART = 0xF0300000
THR = UART + 0x20
IER = UART + 0x24
FCR = UART + 0x28
LCR = UART + 0x2C
LSR = UART + 0x34
CLK = 50000000          # xung nhịp UART2 (đã đo: 50 MHz)
BAUD = 115200
DIV = CLK // (16 * BAUD)
IMG = 0x00100000
BUF = IMG - 8
TXB = 0x00150000
MAXLEN = 0x40000        # payload tối đa 256 KB (bảo vệ DDR3, TXB nằm sau IMG 0x50000 byte)

def uart_init():
    mem32[LCR] = 0x80
    mem32[THR] = DIV & 0xFF
    mem32[IER] = DIV >> 8
    mem32[LCR] = 0x03
    mem32[FCR] = 0x07

def uart_putc(c):
    while (mem32[LSR] & 0x20) == 0:
        pass
    mem32[THR] = c

def uart_getc():
    while (mem32[LSR] & 0x01) == 0:
        pass
    return mem32[THR] & 0xFF

def crc16_byte(crc, b):
    crc = crc ^ (b << 8)
    for j in range(8):
        if crc & 0x8000:
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF
        else:
            crc = (crc << 1) & 0xFFFF
    return crc

def send_byte_crc(crc, b):
    uart_putc(b)
    return crc16_byte(crc, b)

def recv_packet(buf):
    state = 0
    while state < 2:
        b = uart_getc()
        if state == 0:
            if b == 0xAA:
                state = 1
        else:
            if b == 0x55:
                state = 2
            else:
                if b != 0xAA:
                    state = 0
    crc = 0xFFFF
    cmd = uart_getc()
    crc = crc16_byte(crc, cmd)
    mem8[buf] = cmd
    n = 0
    for k in range(4):
        b = uart_getc()
        crc = crc16_byte(crc, b)
        n = n | (b << (k << 3))
    mem32[buf + 4] = n
    if n > MAXLEN:
        return 2
    for i in range(n):
        b = uart_getc()
        mem8[buf + 8 + i] = b
        crc = crc16_byte(crc, b)
    lo = uart_getc()
    hi = uart_getc()
    if (lo | (hi << 8)) != crc:
        return 1
    return 0

def send_packet(buf):
    uart_putc(0xAA)
    uart_putc(0x55)
    cmd = mem8[buf]
    n = mem32[buf + 4]
    crc = send_byte_crc(0xFFFF, cmd)
    for k in range(4):
        crc = send_byte_crc(crc, (n >> (k << 3)) & 0xFF)
    for i in range(n):
        crc = send_byte_crc(crc, mem8[buf + 8 + i])
    uart_putc(crc & 0xFF)
    uart_putc(crc >> 8)

def crc16_buf(addr, n):
    crc = 0xFFFF
    for i in range(n):
        crc = crc16_byte(crc, mem8[addr + i])
    return crc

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