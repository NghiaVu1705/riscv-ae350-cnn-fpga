UART = 0xF0300000
THR = UART + 0x20      # THR / RBR / DLL
IER = UART + 0x24      # IER / DLM
FCR = UART + 0x28
LCR = UART + 0x2C
LSR = UART + 0x34
CLK = 50000000          # TODO: thay bằng xung nhịp UART2 thật (Hz)
BAUD = 115200
DIV = CLK // (16 * BAUD)

def uart_init():
    mem32[LCR] = 0x80          # DLAB = 1
    mem32[THR] = DIV & 0xFF    # DLL
    mem32[IER] = DIV >> 8      # DLM
    mem32[LCR] = 0x03          # 8 bit, không parity, 1 stop, DLAB = 0
    mem32[FCR] = 0x07          # bật FIFO, xóa FIFO nhận và gửi

def uart_putc(c):
    while (mem32[LSR] & 0x20) == 0:    # chờ THR trống
        pass
    mem32[THR] = c

def delay(n):
    for i in range(n):
        pass

def main():
    uart_init()
    while True:
        uart_putc(65)          # 'A'
        uart_putc(10)          # xuống dòng
        delay(2000000)