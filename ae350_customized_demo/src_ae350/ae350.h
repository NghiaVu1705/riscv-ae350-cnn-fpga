/* Gowin RiscV_AE350_SOC + LPR CNN Accelerator Bare-Metal Hardware Map (MUG1029) */
#ifndef AE350_H
#define AE350_H

#include <stdint.h>

/* ---- Memory Map ---- */
#define AE350_DDR_BASE          0x00000000u  /* 16 MB DDR3 window via AHB Slave 0 */
#define AE350_CNN_BASE          0x01000000u  /* 16x9 PE CNN + Video/HDMI via AHB Slave 1 (bit 24) */
#define AE350_FLASH_BASE        0x80000000u  /* SPI Flash XIP (flash offset 0x600000) */
#define AE350_ILM_BASE          0xA0000000u  /* 64 KB Instruction Local Memory */
#define AE350_DLM_BASE          0xA0200000u  /* 64 KB Data Local Memory */
#define AE350_UART2_BASE        0xF0300000u  /* ATCUART100 (TXD=P15, RXD=N16 on BL616 USB-C) */
#define AE350_GPIO_BASE         0xF0700000u  /* GPIO LED[3:0] active-LOW, KEY[6:4] */

/* ---- Fixed DDR3 Buffer Map (docs/MEMORY_MAP.md) ---- */
#define DDR_IMG_320x240_ADDR    0x00000000u  /* 76,800 B grayscale camera frame */
#define DDR_WORK_BOXES_ADDR     0x00020000u  /* Detection boxes scratch */
#define DDR_RESP_BUF_ADDR       0x00030000u  /* UART2 response buffer (8 KB) */
#define DDR_CPU_PING_ADDR       0x00040000u  /* 64 KB CPU-fallback ping buffer */
#define DDR_CPU_PONG_ADDR       0x00050000u  /* 64 KB CPU-fallback pong buffer */
#define DDR_TEST_256K_ADDR      0x00100000u  /* 256 KB DDR3 self-test region */

/* ---- LPR CNN Accelerator MMIO Registers (Base 0x4000_0000) ---- */
#define CNN_REG_CTRL            (AE350_CNN_BASE + 0x00u) /* W: b0=start, b1=soft_rst */
#define CNN_REG_STATUS          (AE350_CNN_BASE + 0x04u) /* R/W1C: b0=busy, b1=done */
#define CNN_REG_DESC_BASE       (AE350_CNN_BASE + 0x08u) /* R/W: first layer index */
#define CNN_REG_N_LAYER         (AE350_CNN_BASE + 0x0Cu) /* R/W: number of layers */
#define CNN_REG_CYCLE_CNT       (AE350_CNN_BASE + 0x10u) /* R: 50/100 MHz cycle count */
#define CNN_REG_MAC_CNT         (AE350_CNN_BASE + 0x14u) /* R: executed MAC count */
#define CNN_REG_VERSION         (AE350_CNN_BASE + 0x18u) /* R: 0x01001009 (v1.0 16x9) */
#define CNN_REG_SCRATCH         (AE350_CNN_BASE + 0x1Cu) /* R/W: bus test scratch */

#define CNN_DESC_RAM_BASE       (AE350_CNN_BASE + 0x00010000u) /* 1 KB (32 x 32 B) */
#define CNN_PING_RAM_BASE       (AE350_CNN_BASE + 0x00020000u) /* 64 KB Ping Fmap */
#define CNN_PONG_RAM_BASE       (AE350_CNN_BASE + 0x00030000u) /* 64 KB Pong Fmap */
#define CNN_WEIGHT_RAM_BASE     (AE350_CNN_BASE + 0x00040000u) /* 256 KB Weights+Q */

/* ---- OV5640 Camera + Dual-HDMI 720p60 OSD Registers (0x4008_0000 - 0x400A_00FF) ---- */
#define VID_HD_FRAME_BASE       0x00E00000u  /* Pinned 1280x720 RGB565, 2560 bytes/line */
#define VID_REG_SNAPSHOT        (AE350_CNN_BASE + 0x000A0080u) /* 0x4844 signature, bit 0 req/ACK */
#define VID_REG_SHARP           (AE350_CNN_BASE + 0x000A0084u) /* 0x5348 signature, profiles 0..2 */
#define VID_FB_BASE             (AE350_CNN_BASE + 0x00080000u) /* 320x240 FB */
#define VID_REG_CTRL            (AE350_CNN_BASE + 0x000A0000u) /* b0=freeze b1=hil b2=osd b3=tpg */
#define VID_REG_STATUS          (AE350_CNN_BASE + 0x000A0004u) /* [31:16]=0xCA56 [15:8]=fcnt b3=act */
#define VID_REG_OSD_NBOX        (AE350_CNN_BASE + 0x000A0008u) /* [2:0] 0..4 boxes */
#define VID_REG_OSD_STATS       (AE350_CNN_BASE + 0x000A000Cu) /* latency ms */
#define VID_REG_OSD_SLOT0       (AE350_CNN_BASE + 0x000A0010u) /* 4 slots x 28 B */
#define FLASH_LPRW_BASE         (AE350_FLASH_BASE + 0x00100000u) /* Flash @ 0x700000 */
#define LPRW_MAGIC_U32          0x5752504Cu                    /* "LPRW" */

#define CNN_STATUS_BUSY         (1u << 0)
#define CNN_STATUS_DONE         (1u << 1)

/* ---- UART2 (Andes ATCUART100, APB_CLK = 50 MHz) ---- */
#define UART_RBR_THR            (AE350_UART2_BASE + 0x20u)
#define UART_IER_DLM            (AE350_UART2_BASE + 0x24u)
#define UART_IIR_FCR            (AE350_UART2_BASE + 0x28u)
#define UART_LCR                (AE350_UART2_BASE + 0x2Cu)
#define UART_MCR                (AE350_UART2_BASE + 0x30u)
#define UART_LSR                (AE350_UART2_BASE + 0x34u)
#define UART_LSR_DR             (1u << 0)
#define UART_LSR_THRE           (1u << 5)
#define UART_DIV_115200         27u  /* GW5AST AE350 UART2 APB_CLK=50 MHz: 50e6/(16*27)=115741 */
#define UART_DIV_921600         3u

/* ---- GPIO Registers ---- */
#define GPIO_IDREV              0x00u
#define GPIO_CFG                0x10u
#define GPIO_DATAIN             0x20u
#define GPIO_DATAOUT            0x24u
#define GPIO_CHANNELDIR         0x28u
#define GPIO_DOUTCLEAR          0x2Cu
#define GPIO_DOUTSET            0x30u

#define LED0_BIT                (1u << 0)
#define LED1_BIT                (1u << 1)
#define LED2_BIT                (1u << 2)
#define LED3_BIT                (1u << 3)
#define LED_ALL                 (LED0_BIT | LED1_BIT | LED2_BIT | LED3_BIT)
#define KEY_MASK                (0x7u << 4)

static inline void reg_write(uint32_t addr, uint32_t val)
{
    *(volatile uint32_t *)(uintptr_t)addr = val;
}

static inline uint32_t reg_read(uint32_t addr)
{
    return *(volatile uint32_t *)(uintptr_t)addr;
}

#ifdef __riscv
static inline uint32_t ae350_rdcycle(void)
{
    uint32_t c;
    __asm__ volatile ("csrr %0, mcycle" : "=r"(c));
    return c;
}
#else
static inline uint32_t ae350_rdcycle(void) { return 0; }
#endif

#endif /* AE350_H */
