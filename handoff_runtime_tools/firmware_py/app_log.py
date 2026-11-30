
# app_log.py - Moc 1: kiem tra UART va bo dem thoi gian

def main():
    uart_init()
    uart_puts("\r\nAE350 log test, mcycle 800 MHz\r\n")

    n = 0

    while True:
        t0 = ticks_us()

        delay_ms(1000)

        dt = ticks_us() - t0

        uart_puts("n=")
        uart_putn(n)

        uart_puts(" ms=")
        uart_putn(ticks_ms())

        uart_puts(" dt_us=")
        uart_putn(dt)

        uart_puts(" hex=0x")
        uart_puth(ticks_ms())

        uart_puts("\r\n")

        n += 1
