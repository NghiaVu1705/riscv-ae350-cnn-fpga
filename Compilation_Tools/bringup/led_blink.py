from machine import mem32

# ---- ae350.h ----
AE350_GPIO_BASE = 0xF0700000

GPIO_CHANNELDIR = 0x28
GPIO_DOUTCLEAR  = 0x2C
GPIO_DOUTSET    = 0x30

LED0_BIT = 1 << 0
LED1_BIT = 1 << 1
LED2_BIT = 1 << 2
LED_ALL  = LED0_BIT | LED1_BIT | LED2_BIT


def reg_write(addr, val):
    mem32[addr] = val


# ---- main.c ----
def delay(count):
    while count:
        count -= 1
        pass  # nop


def gpio_init_leds():
    # Direction: 1 = output for LED bits
    reg_write(AE350_GPIO_BASE + GPIO_CHANNELDIR, LED_ALL)

    # Drive all LED bits low first
    reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, LED_ALL)


def led_write_level(bit, high):
    if high:
        reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, bit)
    else:
        reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, bit)


def main():
    gpio_init_leds()

    while True:
        bits = (LED0_BIT, LED1_BIT, LED2_BIT)

        # Phase A: one LED high at a time
        for i in range(3):
            reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, LED_ALL)
            reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, bits[i])
            delay(40000000)

        # All high
        reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, LED_ALL)
        delay(40000000)

        # Phase B: one LED low at a time (rest high)
        for i in range(3):
            reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, LED_ALL)
            reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, bits[i])
            delay(40000000)

        # All low
        reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, LED_ALL)
        delay(40000000)