# uart_proto.py - thu vien: UART2, goi nhi phan CRC16, in so, timer mcycle (CPU 800 MHz).
# Khong co main(): ghep voi mot app_*.py, vi du
#   python py2bin.py uart_proto.py app_log.py -o out\fw.bin
UART = 0xF0300000
THR = UART + 0x20
IER = UART + 0x24
FCR = UART + 0x28
LCR = UART + 0x2C
LSR = UART + 0x34
CLK = 50000000          # xung nhip UART2 (da do: 50 MHz)
BAUD = 115200
DIV = CLK // (16 * BAUD)
CPU_HZ = 800000000      # tan so mcycle (da do bang measure_mcycle.py: 800,1 MHz)
D_MS = CPU_HZ // 1000
D_US = CPU_HZ // 1000000
HQ_MS = 4294967296 // D_MS
HR_MS = 4294967296 % D_MS
HQ_US = 4294967296 // D_US
HR_US = 4294967296 % D_US
IMG = 0x00100000
BUF = IMG - 8
TXB = 0x00150000
MAXLEN = 0x40000        # payload toi da 256 KB (bao ve DDR3)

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

def uart_getc_to(ms):
    t = ticks_ms()
    while (mem32[LSR] & 0x01) == 0:
        if ticks_ms() - t >= ms:
            return -1
    return mem32[THR] & 0xFF

def uart_putn(v):
    if v >= 10:
        uart_putn(v // 10)
    uart_putc(48 + v % 10)

def uart_putd(v):
    if slt(v, 0):
        uart_putc(45)
        v = -v
    uart_putn(v)

def uart_puth(v):
    for k in range(8):
        d = (v >> (28 - (k << 2))) & 15
        if d < 10:
            uart_putc(48 + d)
        else:
            uart_putc(55 + d)

def cyc_div(hi, lo, d, hq, hr):
    b = hi * hr
    return hi * hq + lo // d + b // d + ((lo % d) + (b % d)) // d

def ticks_ms():
    hi = mcycleh()
    lo = mcycle()
    hi2 = mcycleh()
    if hi2 != hi:
        lo = mcycle()
        hi = hi2
    return cyc_div(hi, lo, D_MS, HQ_MS, HR_MS)

def ticks_us():
    hi = mcycleh()
    lo = mcycle()
    hi2 = mcycleh()
    if hi2 != hi:
        lo = mcycle()
        hi = hi2
    return cyc_div(hi, lo, D_US, HQ_US, HR_US)

def delay_ms(n):
    t = ticks_ms()
    while ticks_ms() - t < n:
        pass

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
    cmd = uart_getc_to(500)
    if slt(cmd, 0):
        return 3
    crc = crc16_byte(crc, cmd)
    mem8[buf] = cmd
    n = 0
    for k in range(4):
        b = uart_getc_to(500)
        if slt(b, 0):
            return 3
        crc = crc16_byte(crc, b)
        n = n | (b << (k << 3))
    mem32[buf + 4] = n
    if n > MAXLEN:
        return 2
    for i in range(n):
        b = uart_getc_to(500)
        if slt(b, 0):
            return 3
        mem8[buf + 8 + i] = b
        crc = crc16_byte(crc, b)
    lo = uart_getc_to(500)
    hi = uart_getc_to(500)
    if slt(lo, 0) or slt(hi, 0):
        return 3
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