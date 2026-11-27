/* Gowin RiscV_AE350_SOC bare-metal register map (MUG1029). */
#ifndef AE350_H
#define AE350_H

#include <stdint.h>

/* ---- Memory map ---- */
#define AE350_DDR_BASE          0x00000000u
#define AE350_FLASH_BASE        0x80000000u  /* SPI Flash / ROM (instruction) */
#define AE350_ILM_BASE          0xA0000000u  /* Instruction Local Memory (ITCM) */
#define AE350_DLM_BASE          0xA0200000u  /* Data Local Memory (DTCM) */
#define AE350_GPIO_BASE         0xF0700000u
#define AE350_UART2_BASE        0xF0300000u

/* ---- GPIO registers (offset from GPIO base) ---- */
#define GPIO_IDREV              0x00u
#define GPIO_CFG                0x10u
#define GPIO_DATAIN             0x20u
#define GPIO_DATAOUT            0x24u  /* RO snapshot; write via SET/CLEAR */
#define GPIO_CHANNELDIR         0x28u  /* 0=in, 1=out */
#define GPIO_DOUTCLEAR          0x2Cu
#define GPIO_DOUTSET            0x30u

/*
 * Top-level RTL:
 *   .GPIO({KEY[2:0], LED[3:0]})
 * so LED occupies GPIO bits [3:0], KEY occupies bits [6:4].
 */
#define LED0_BIT                (1u << 0)
#define LED1_BIT                (1u << 1)
#define LED2_BIT                (1u << 2)
#define LED3_BIT                (1u << 3)
#define LED_ALL                 (LED0_BIT | LED1_BIT | LED2_BIT | LED3_BIT)
#define KEY_MASK                (0x7u << 4)

static inline void reg_write(uint32_t addr, uint32_t val)
{
    *(volatile uint32_t *)addr = val;
}

static inline uint32_t reg_read(uint32_t addr)
{
    return *(volatile uint32_t *)addr;
}

#endif /* AE350_H */
