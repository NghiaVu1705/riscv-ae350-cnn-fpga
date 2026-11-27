/*
 * AE350 LED blink (bare-metal)
 *
 * Target: Tang Mega 138K Pro + ae350_customized_demo FPGA design
 * LEDs: GPIO bits [2:0]  (RTL: .GPIO({KEY, LED}))
 *
 * Link style: BUILD_XIP — code @ SPI Flash 0x80000000, data/stack @ DLM 0xA0200000
 *
 * Programming (Gowin Programmer, one shared SPI flash on MSPI pins):
 *   1) exFlash Erase, Program        ae350_customized_demo.fs @ 0x000000
 *   2) exFlash C Bin Erase, Program  led_blink.bin            @ 0x600000
 *   3) Power-cycle the board (CPU 0x80000000 maps to flash offset 0x600000)
 */
#include "ae350.h"

/* Busy-wait. ~40M iterations ≈ 0.3-0.5 s at 800 MHz with I-cache on. */
static void delay(volatile uint32_t count)
{
    while (count--) {
        __asm__ volatile ("nop");
    }
}

static void gpio_init_leds(void)
{
    /* Direction: 1 = output for LED bits */
    reg_write(AE350_GPIO_BASE + GPIO_CHANNELDIR, LED_ALL);

    /* Drive all LED bits low first */
    reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, LED_ALL);
}

/* Toggle one bit using SET/CLEAR (DATAOUT is RO on AE350 GPIO). */
static void led_write_level(uint32_t bit, int high)
{
    if (high) {
        reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, bit);
    } else {
        reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, bit);
    }
}

int main(void)
{
    gpio_init_leds();
    (void)delay;
    (void)led_write_level;

    /* Active-LOW: keep all 4 LEDs driven low (ON) continuously. */
    for (;;) {
        reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, LED_ALL);
        __asm__ volatile ("nop");
    }

    return 0;
}
