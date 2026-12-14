/* =============================================================================
 * lpr_main.c — Complete Bare-Metal LPR Firmware for Gowin RISC-V AE350
 * Supports BOTH:
 *   - Hardware CNN Accelerator @ 0x4000_0000 (16x9 PE, 144 MACs/cycle)
 *   - Bit-exact INT8 CPU Baseline on AE350 (for speedup benchmarking)
 * ========================================================================== */
#include <stdint.h>
#include <stddef.h>
#include "ae350.h"
#include "lpr_core.h"

void *memcpy(void *dst, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dst;
}

/* UART2 framed binary protocol commands */
#define CMD_PING            0x01u
#define CMD_DDR_TEST        0x02u
#define CMD_LOAD_DESC       0x03u
#define CMD_LOAD_WEIGHTS    0x04u
#define CMD_RUN_LPR         0x05u
#define CMD_CRC_MEM         0x06u
#define CMD_RUN_CNN_RAW     0x07u
#define CMD_RUN_LPR_CPU     0x08u  /* Same pipeline executed on AE350 CPU (baseline) */

#define DET_DESC_BASE       0
#define DET_N_LAYERS        6
#define OCR_DESC_BASE       6
#define OCR_N_LAYERS        7

static void gpio_init(void)
{
    reg_write(AE350_GPIO_BASE + GPIO_CHANNELDIR, LED_ALL);
    reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, LED_ALL); /* all OFF (active-LOW) */
}

static void led_set(uint32_t mask)
{
    reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, LED_ALL);
    reg_write(AE350_GPIO_BASE + GPIO_DOUTCLEAR, mask & LED_ALL);
}

static void uart_init(uint32_t div)
{
    reg_write(UART_LCR, 0x83u);
    reg_write(UART_RBR_THR, div & 0xFFu);
    reg_write(UART_IER_DLM, (div >> 8) & 0xFFu);
    reg_write(UART_LCR, 0x03u);
    reg_write(UART_IIR_FCR, 0x07u);
    reg_write(UART_MCR, 0x00u);
}

static void uart_putc(uint8_t c)
{
    while ((reg_read(UART_LSR) & UART_LSR_THRE) == 0u) {
        __asm__ volatile ("nop");
    }
    reg_write(UART_RBR_THR, c);
}

static void uart_puts(const char *s)
{
    while (*s) uart_putc((uint8_t)*s++);
}

static void uart_put_hex32(uint32_t v)
{
    static const char hx[] = "0123456789ABCDEF";
    uart_puts("0x");
    for (int i = 7; i >= 0; i--) uart_putc((uint8_t)hx[(v >> (i * 4)) & 0xFu]);
}

static void uart_put_u32(uint32_t v)
{
    char buf[12];
    int n = 0;
    if (v == 0u) { uart_putc('0'); return; }
    while (v > 0u) { buf[n++] = (char)('0' + (v % 10u)); v /= 10u; }
    while (n > 0) uart_putc((uint8_t)buf[--n]);
}

static uint8_t uart_getc(void)
{
    while ((reg_read(UART_LSR) & UART_LSR_DR) == 0u) {
        __asm__ volatile ("nop");
    }
    return (uint8_t)(reg_read(UART_RBR_THR) & 0xFFu);
}

static uint32_t uart_read_u32(void)
{
    uint32_t b0 = uart_getc();
    uint32_t b1 = uart_getc();
    uint32_t b2 = uart_getc();
    uint32_t b3 = uart_getc();
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static void proto_send(uint8_t cmd, const uint8_t *buf, uint32_t len)
{
    uint16_t crc = 0xFFFFu;
    crc = lpr_crc16_update(crc, cmd);
    crc = lpr_crc16_update(crc, (uint8_t)(len & 0xFFu));
    crc = lpr_crc16_update(crc, (uint8_t)((len >> 8) & 0xFFu));
    crc = lpr_crc16_update(crc, (uint8_t)((len >> 16) & 0xFFu));
    crc = lpr_crc16_update(crc, (uint8_t)((len >> 24) & 0xFFu));

    uart_putc(0xAAu);
    uart_putc(0x55u);
    uart_putc(cmd);
    uart_putc((uint8_t)(len & 0xFFu));
    uart_putc((uint8_t)((len >> 8) & 0xFFu));
    uart_putc((uint8_t)((len >> 16) & 0xFFu));
    uart_putc((uint8_t)((len >> 24) & 0xFFu));
    for (uint32_t i = 0; i < len; i++) {
        uint8_t b = buf[i];
        uart_putc(b);
        crc = lpr_crc16_update(crc, b);
    }
    uart_putc((uint8_t)(crc & 0xFFu));
    uart_putc((uint8_t)((crc >> 8) & 0xFFu));
}

static uint32_t cnn_fpga_run(uint32_t desc_base, uint32_t n_layer)
{
    reg_write(CNN_REG_STATUS, CNN_STATUS_DONE); /* W1C */
    reg_write(CNN_REG_DESC_BASE, desc_base);
    reg_write(CNN_REG_N_LAYER, n_layer);
    reg_write(CNN_REG_CTRL, 1u);
    while ((reg_read(CNN_REG_STATUS) & CNN_STATUS_DONE) == 0u) {
        __asm__ volatile ("nop");
    }
    return reg_read(CNN_REG_CYCLE_CNT);
}

static uint32_t ddr3_selftest(uint32_t n_words)
{
    volatile uint32_t *p = (volatile uint32_t *)DDR_TEST_256K_ADDR;
    for (uint32_t i = 0; i < n_words; i++) {
        p[i] = (i * 0x9E3779B1u) ^ 0xA5A55A5Au;
    }
    uint32_t errs = 0;
    for (uint32_t i = 0; i < n_words; i++) {
        if (p[i] != ((i * 0x9E3779B1u) ^ 0xA5A55A5Au)) errs++;
    }
    return errs;
}

static uint32_t g_weights_ready  = 0u;
static uint32_t g_last_frame_cnt = 256u;
static uint32_t g_last_hd_seq    = 256u;
static uint32_t g_hd_inferences;
static uint32_t g_force_bsram    = 0u;
static uint32_t g_tpg_mode       = 0u;

static uint32_t live_vid_ctrl(void)
{
    return g_tpg_mode ? 0x0Cu : (g_force_bsram ? 0x06u : 0x04u);
}

static int acquire_hd_frame(void)
{
    reg_write(VID_REG_SNAPSHOT, 0u);
    for (int n = 0; n < 1024 && (reg_read(VID_REG_SNAPSHOT) & 1u); ++n) {}
    if (reg_read(VID_REG_SNAPSHOT) & 1u) return 0;
    reg_write(VID_REG_SNAPSHOT, 1u);
    for (int n = 0; n < 1024; ++n)
        if (reg_read(VID_REG_SNAPSHOT) & 1u) return 1;
    reg_write(VID_REG_SNAPSHOT, 0u);
    return 0;
}

static void osd_push_dets(const lpr_det_t *dets, int n_det, uint32_t det_cyc, uint32_t ocr_cyc)
{
    if ((reg_read(VID_REG_STATUS) >> 16) != 0xCA56u) return;
    uint32_t n_show = (n_det > 4) ? 4u : (uint32_t)n_det;
    reg_write(VID_REG_OSD_NBOX, n_show);
    reg_write(VID_REG_OSD_STATS, (det_cyc + ocr_cyc) / 50000u);
    for (uint32_t i = 0; i < n_show; i++) {
        uint32_t slot = VID_REG_OSD_SLOT0 + i * 28u;
        uint32_t tlen = dets[i].text_len;
        if (tlen > 12u) tlen = 12u;
        reg_write(slot + 0u,  (((uint32_t)dets[i].y0) << 16) | ((uint32_t)dets[i].x0 & 0xFFFFu));
        reg_write(slot + 4u,  (((uint32_t)dets[i].y1) << 16) | ((uint32_t)dets[i].x1 & 0xFFFFu));
        reg_write(slot + 8u,  ((tlen & 0xFFu) << 8) | ((uint32_t)dets[i].score & 0xFFu));
        const uint8_t *t = (const uint8_t *)dets[i].text;
        uint32_t w0 = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
        uint32_t w1 = (uint32_t)t[4] | ((uint32_t)t[5] << 8) | ((uint32_t)t[6] << 16) | ((uint32_t)t[7] << 24);
        uint32_t w2 = (uint32_t)t[8] | ((uint32_t)t[9] << 8) | ((uint32_t)t[10] << 16) | ((uint32_t)t[11] << 24);
        reg_write(slot + 12u, w0);
        reg_write(slot + 16u, w1);
        reg_write(slot + 20u, w2);
    }
}

static uint32_t try_autoload_weights_from_flash(void)
{
    const volatile uint32_t *fl = (const volatile uint32_t *)FLASH_LPRW_BASE;
    if (fl[0] != LPRW_MAGIC_U32) return 0u;
    uint32_t desc_off = fl[3];
    uint32_t data_off = fl[4];
    uint32_t total_b  = fl[5];
    if (data_off <= desc_off || total_b <= data_off || total_b > 262144u) return 0u;
    volatile uint32_t *ddst = (volatile uint32_t *)CNN_DESC_RAM_BASE;
    volatile uint32_t *wdst = (volatile uint32_t *)CNN_WEIGHT_RAM_BASE;
    uint32_t n_dw = (data_off - desc_off) >> 2;
    uint32_t n_ww = (total_b - data_off) >> 2;
    for (uint32_t i = 0; i < n_dw; i++) ddst[i] = fl[(desc_off >> 2) + i];
    for (uint32_t i = 0; i < n_ww; i++) wdst[i] = fl[(data_off >> 2) + i];
    return 1u;
}

static void uart_log_status(void)
{
    uint32_t hw  = reg_read(CNN_REG_VERSION);
    uint32_t vst = reg_read(VID_REG_STATUS);
    uart_puts("[LPR-AE350] HW="); uart_put_hex32(hw);
    uart_puts(" VID="); uart_put_hex32(vst);
    uart_puts(" i2c_done="); uart_put_u32(vst & 1u);
    uart_puts(" i2c_err="); uart_put_u32((vst >> 1) & 1u);
    uart_puts(" tmds="); uart_put_u32((vst >> 2) & 1u);
    uart_puts(" cam="); uart_put_u32((vst >> 3) & 1u);
    uart_puts(" hd="); uart_put_u32((vst >> 4) & 1u);
    uart_puts(" drop="); uart_put_u32((vst >> 5) & 1u);
    uart_puts(" uf="); uart_put_u32((vst >> 6) & 1u);
    uart_puts(" fb="); uart_puts(g_tpg_mode ? "tpg" : (g_force_bsram ? "bsram" : "hd"));
    uint32_t sharp = reg_read(VID_REG_SHARP);
    if ((sharp >> 16) == 0x5348u) {
        uart_puts(" sharp="); uart_put_u32(sharp & 3u);
    }
    uart_puts(" fcnt="); uart_put_u32((vst >> 8) & 0xFFu);
    uart_puts(" weights="); uart_put_u32(g_weights_ready);
    uart_puts("\r\n");
}

static void uart_log_cam_dets(uint32_t fcnt, const lpr_det_t *dets, int n_det, uint32_t det_cyc, uint32_t ocr_cyc)
{
    uart_puts("[CAM #"); uart_put_u32(fcnt);
    uart_puts("] det="); uart_put_u32((uint32_t)n_det);
    for (int i = 0; i < n_det; i++) {
        uart_puts(" | ");
        for (uint16_t k = 0; k < dets[i].text_len; k++) uart_putc((uint8_t)dets[i].text[k]);
        uart_puts(" ("); uart_put_u32((uint32_t)dets[i].x0);
        uart_putc(',');  uart_put_u32((uint32_t)dets[i].y0);
        uart_puts(")-("); uart_put_u32((uint32_t)dets[i].x1);
        uart_putc(',');  uart_put_u32((uint32_t)dets[i].y1);
        uart_puts(") sc="); uart_put_u32(dets[i].score);
    }
    uart_puts(" | det="); uart_put_u32(det_cyc / 50000u);
    uart_puts("ms ocr="); uart_put_u32(ocr_cyc / 50000u);
    uart_puts("ms\r\n");
}

static void run_lpr_pipeline(int use_cpu, uint8_t cmd_echo, int send_uart, uint32_t cam_fcnt, int native_hd)
{
    const uint8_t *img = (const uint8_t *)DDR_IMG_320x240_ADDR;
    uint8_t *resp      = (uint8_t *)DDR_RESP_BUF_ADDR;
    int8_t *ping       = (int8_t *)(use_cpu ? DDR_CPU_PING_ADDR : CNN_PING_RAM_BASE);
    int8_t *pong       = (int8_t *)(use_cpu ? DDR_CPU_PONG_ADDR : CNN_PONG_RAM_BASE);
    const lpr_layer_desc_t *descs = (const lpr_layer_desc_t *)CNN_DESC_RAM_BASE;
    const uint32_t *weights       = (const uint32_t *)CNN_WEIGHT_RAM_BASE;

    led_set(LED0_BIT | LED1_BIT);

    const volatile uint16_t *frame = (const volatile uint16_t *)VID_HD_FRAME_BASE;
    int center = native_hd && ((g_hd_inferences++ & 3u) != 3u);
    uint32_t pre_cyc = 0, det_cyc = 0, decode_cyc = 0;
    lpr_det_t dets[LPR_MAX_DETS];
    int n_det = 0;
    for (int pass = 0; pass < (native_hd ? 2 : 1); ++pass) {
        uint32_t t0 = ae350_rdcycle();
        if (native_hd) lpr_hd_detector_input(frame, ping, center);
        else lpr_resize_320x240_to_160x128_int8(img, ping);
        uint32_t t1 = ae350_rdcycle();
        pre_cyc += t1 - t0;
        if (use_cpu) {
            lpr_cnn_run_model_cpu(descs, weights, DET_DESC_BASE, DET_N_LAYERS, ping, pong);
            det_cyc += ae350_rdcycle() - t1;
        } else {
            det_cyc += cnn_fpga_run(DET_DESC_BASE, DET_N_LAYERS);
        }
        uint32_t t2 = ae350_rdcycle();
        n_det = lpr_decode_plate_nms(ping, dets, LPR_MAX_DETS);
        if (center) lpr_hd_map_center_dets(dets, n_det);
        decode_cyc += ae350_rdcycle() - t2;
        if (n_det != 0) break;
        center = !center;
    }
    uint32_t t3 = ae350_rdcycle();

    uint32_t ocr_cyc_sum = 0;
    uint32_t pos = 20u;
    for (int i = 0; i < n_det; i++) {
        if (native_hd) lpr_hd_crop_160x48(frame, dets[i].x0, dets[i].y0, dets[i].x1, dets[i].y1, ping);
        else lpr_crop_resize_160x48_int8(img, dets[i].x0, dets[i].y0, dets[i].x1, dets[i].y1, ping);
        if (use_cpu) {
            uint32_t c0 = ae350_rdcycle();
            lpr_cnn_run_model_cpu(descs, weights, OCR_DESC_BASE, OCR_N_LAYERS, ping, pong);
            ocr_cyc_sum += ae350_rdcycle() - c0;
        } else {
            ocr_cyc_sum += cnn_fpga_run(OCR_DESC_BASE, OCR_N_LAYERS);
        }
        dets[i].text_len = (uint16_t)lpr_ctc_greedy_decode(pong, dets[i].text, 16);

        uint16_t *h = (uint16_t *)(resp + pos);
        h[0] = (uint16_t)dets[i].x0;
        h[1] = (uint16_t)dets[i].y0;
        h[2] = (uint16_t)dets[i].x1;
        h[3] = (uint16_t)dets[i].y1;
        h[4] = dets[i].score;
        h[5] = dets[i].text_len;
        for (int k = 0; k < 16; k++) resp[pos + 12u + (uint32_t)k] = (uint8_t)dets[i].text[k];
        pos += 28u;
    }
    if (native_hd) reg_write(VID_REG_SNAPSHOT, 0u);
    uint32_t t4 = ae350_rdcycle();

    uint32_t *hdr = (uint32_t *)resp;
    hdr[0] = (uint32_t)n_det;
    hdr[1] = pre_cyc;
    hdr[2] = det_cyc;
    hdr[3] = ocr_cyc_sum;
    hdr[4] = decode_cyc + (t4 - t3);

    osd_push_dets(dets, n_det, det_cyc, ocr_cyc_sum);
    led_set(LED0_BIT | LED3_BIT);
    if (send_uart) {
        proto_send(cmd_echo, resp, pos);
    } else {
        uart_log_cam_dets(cam_fcnt, dets, n_det, det_cyc, ocr_cyc_sum);
    }
}

static void handle_command(uint8_t cmd, uint32_t len)
{
    uint8_t *rx   = (uint8_t *)DDR_IMG_320x240_ADDR;
    uint32_t *rxw = (uint32_t *)DDR_IMG_320x240_ADDR;
    uint8_t *resp = (uint8_t *)DDR_RESP_BUF_ADDR;
    uint32_t *rw  = (uint32_t *)DDR_RESP_BUF_ADDR;

    switch (cmd) {
        case CMD_PING:
            rw[0] = reg_read(CNN_REG_VERSION);
            rw[1] = reg_read(CNN_REG_STATUS);
            rw[2] = ae350_rdcycle();
            proto_send(CMD_PING, resp, 12u);
            break;

        case CMD_DDR_TEST: {
            uint32_t t0 = ae350_rdcycle();
            rw[0] = ddr3_selftest(65536u); /* 256 KB */
            rw[1] = ae350_rdcycle() - t0;
            proto_send(CMD_DDR_TEST, resp, 8u);
            break;
        }

        case CMD_LOAD_DESC: {
            uint32_t off = rxw[0];
            uint32_t nw = (len - 4u) >> 2;
            volatile uint32_t *dst = (volatile uint32_t *)CNN_DESC_RAM_BASE + off;
            for (uint32_t i = 0; i < nw; i++) dst[i] = rxw[1u + i];
            rw[0] = nw;
            proto_send(CMD_LOAD_DESC, resp, 4u);
            break;
        }

        case CMD_LOAD_WEIGHTS: {
            uint32_t off = rxw[0];
            uint32_t nw = (len - 4u) >> 2;
            volatile uint32_t *dst = (volatile uint32_t *)CNN_WEIGHT_RAM_BASE + off;
            for (uint32_t i = 0; i < nw; i++) dst[i] = rxw[1u + i];
            g_weights_ready = 1u;
            rw[0] = nw;
            proto_send(CMD_LOAD_WEIGHTS, resp, 4u);
            break;
        }

        case CMD_CRC_MEM:
            rw[0] = (uint32_t)lpr_crc16(rx, len);
            proto_send(CMD_CRC_MEM, resp, 4u);
            break;

        case CMD_RUN_CNN_RAW: {
            uint32_t d_base = rxw[0];
            uint32_t n_lay  = rxw[1];
            uint32_t out_bk = rxw[2];
            uint32_t out_nb = rxw[3];
            uint32_t in_nb  = len - 16u;
            volatile uint8_t *ping = (volatile uint8_t *)CNN_PING_RAM_BASE;
            for (uint32_t i = 0; i < in_nb; i++) ping[i] = rx[16u + i];
            rw[0] = cnn_fpga_run(d_base, n_lay);
            volatile uint8_t *src_out = (volatile uint8_t *)(out_bk ? CNN_PONG_RAM_BASE : CNN_PING_RAM_BASE);
            for (uint32_t i = 0; i < out_nb; i++) resp[4u + i] = src_out[i];
            proto_send(CMD_RUN_CNN_RAW, resp, 4u + out_nb);
            break;
        }

        case CMD_RUN_LPR:
            g_last_hd_seq = 256u;
            if ((reg_read(VID_REG_STATUS) >> 16) == 0xCA56u) {
                reg_write(VID_REG_CTRL, 0x06u); /* hil_fb_mode=1, osd_en=1 */
                volatile uint8_t *vfb = (volatile uint8_t *)VID_FB_BASE;
                for (uint32_t i = 0; i < 76800u; i++) vfb[i] = rx[i];
            }
            run_lpr_pipeline(0, CMD_RUN_LPR, 1, 0u, 0);
            break;

        case CMD_RUN_LPR_CPU:
            g_last_hd_seq = 256u;
            run_lpr_pipeline(1, CMD_RUN_LPR_CPU, 1, 0u, 0);
            break;

        default:
            rw[0] = 0xEEEE0002u;
            proto_send(0xFFu, resp, 4u);
            break;
    }
}

int main(void)
{
    gpio_init();
    uart_init(UART_DIV_115200);
    g_weights_ready = try_autoload_weights_from_flash();
    if ((reg_read(VID_REG_STATUS) >> 16) == 0xCA56u) {
        reg_write(VID_REG_CTRL, 0x04u); /* live camera + osd_en=1 */
    }
    led_set(LED3_BIT);
    uart_puts("\r\n=== LPR RISC-V AE350 + FPGA GW5AST-138B (C Bare-Metal) ===\r\n");
    uart_log_status();
    uart_puts("[LPR-AE350] Ready (115200 8N1). s=status, 0..2=sharp, b=bsram/hd, t=tpg.\r\n");

    for (;;) {
        if ((reg_read(UART_LSR) & UART_LSR_DR) != 0u) {
            uint8_t b0 = (uint8_t)(reg_read(UART_RBR_THR) & 0xFFu);
            if (b0 == 's' || b0 == 'S' || b0 == '?') {
                uart_log_status();
                continue;
            }
            if (b0 == 'b' || b0 == 'B') {
                g_force_bsram ^= 1u;
                g_tpg_mode = 0u;
                g_last_hd_seq = 256u;
                reg_write(VID_REG_SNAPSHOT, 0u);
                reg_write(VID_REG_CTRL, live_vid_ctrl());
                uart_log_status();
                continue;
            }
            if (b0 == 't' || b0 == 'T') {
                g_tpg_mode ^= 1u;
                reg_write(VID_REG_CTRL, live_vid_ctrl());
                uart_log_status();
                continue;
            }
            if (b0 >= '0' && b0 <= '2') {
                if ((reg_read(VID_REG_SHARP) >> 16) == 0x5348u) {
                    reg_write(VID_REG_SHARP, (uint32_t)(b0 - '0'));
                    uart_log_status();
                }
                continue;
            }
            if (b0 != 0xAAu) continue;
            if (uart_getc() != 0x55u) continue;

            uint8_t  cmd = uart_getc();
            uint32_t len = uart_read_u32();
            uint16_t crc = 0xFFFFu;
            crc = lpr_crc16_update(crc, cmd);
            crc = lpr_crc16_update(crc, (uint8_t)(len & 0xFFu));
            crc = lpr_crc16_update(crc, (uint8_t)((len >> 8) & 0xFFu));
            crc = lpr_crc16_update(crc, (uint8_t)((len >> 16) & 0xFFu));
            crc = lpr_crc16_update(crc, (uint8_t)((len >> 24) & 0xFFu));

            uint8_t *rx = (uint8_t *)DDR_IMG_320x240_ADDR;
            for (uint32_t i = 0; i < len; i++) {
                uint8_t b = uart_getc();
                rx[i] = b;
                crc = lpr_crc16_update(crc, b);
            }
            uint16_t rx_crc = (uint16_t)uart_getc() | ((uint16_t)uart_getc() << 8);
            if (rx_crc == crc) {
                handle_command(cmd, len);
            } else {
                *(uint32_t *)DDR_RESP_BUF_ADDR = 0xEEEE0001u;
                proto_send(0xFFu, (uint8_t *)DDR_RESP_BUF_ADDR, 4u);
            }
            continue;
        }

        if (g_weights_ready != 0u && !g_tpg_mode) {
            uint32_t vst = reg_read(VID_REG_STATUS);
            if (((vst >> 16) == 0xCA56u) && ((vst & 0x08u) != 0u)) {
                uint32_t fc = (vst >> 8) & 0xFFu;
                if (fc != g_last_frame_cnt) {
                    g_last_frame_cnt = fc;
                    reg_write(VID_REG_CTRL, live_vid_ctrl());
                    int hd = (!g_force_bsram) && ((reg_read(VID_REG_SNAPSHOT) >> 16) == 0x4844u);
                    if (hd) {
                        if (!(vst & 16u) || !acquire_hd_frame()) continue;
                        fc = (reg_read(VID_REG_SNAPSHOT) >> 8) & 255u;
                        if (fc == g_last_hd_seq) {
                            reg_write(VID_REG_SNAPSHOT, 0u);
                            continue;
                        }
                        g_last_hd_seq = fc;
                    } else {
                        reg_write(VID_REG_CTRL, live_vid_ctrl() | 0x01u);
                        volatile uint8_t *vfb = (volatile uint8_t *)VID_FB_BASE;
                        uint8_t *dst = (uint8_t *)DDR_IMG_320x240_ADDR;
                        for (uint32_t i = 0; i < 76800u; i++) dst[i] = vfb[i];
                        reg_write(VID_REG_CTRL, live_vid_ctrl());
                    }
                    run_lpr_pipeline(0, CMD_RUN_LPR, 0, fc, hd);
                }
            }
        }
    }
}
