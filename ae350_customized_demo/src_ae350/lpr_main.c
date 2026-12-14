/* =============================================================================
 * lpr_main.c — Complete Bare-Metal LPR Firmware for Gowin RISC-V AE350
 * Supports BOTH:
 *   - Hardware CNN Accelerator @ 0x0100_0000 (16x9 PE, 144 MACs/cycle)
 *   - Bit-exact INT8 CPU Baseline on AE350 (for speedup benchmarking)
 *   - MacBook-Grade Live Camera Pipeline:
 *       1) Consistent center-first HD view lock (no 4-frame center<->wide jump)
 *       2) Sub-pixel 1280x720 Deadband + EMA Bounding-Box Motion Filter
 *       3) Q4 INTER_AREA anti-aliased 160x48 crop + Temporal CTC Logit EMA
 *       4) VN Plate Grammar CTC Decoder + 9-Frame Per-Char Majority Stabilizer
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
#define CMD_RUN_LPR_CPU     0x08u

#define DET_DESC_BASE       0
#define DET_N_LAYERS        6
#define OCR_DESC_BASE       6
#define OCR_N_LAYERS        7

#define STAB_WIN            9

typedef struct {
    uint8_t  active;
    uint8_t  miss_cnt;
    uint8_t  ema_valid;
    uint8_t  hist_cnt;
    uint8_t  hist_pos;
    int16_t  hx0, hy0, hx1, hy1;
    int16_t  osd_x0, osd_y0, osd_x1, osd_y1;
    uint16_t last_score;
    uint8_t  locked_len;
    char     locked_raw[16];
    char     hist_txt[STAB_WIN][16];
    uint8_t  hist_len[STAB_WIN];
    uint16_t hist_w[STAB_WIN];
    int16_t  ema_lg_q4[60][32];
} lpr_tracker_t;

static uint32_t      g_weights_ready  = 0u;
static uint32_t      g_last_frame_cnt = 256u;
static uint32_t      g_last_hd_seq    = 256u;
static uint32_t      g_use_stabilizer = 1u;
static int           g_pref_center    = 1;
static lpr_tracker_t g_trk;
static char          g_last_logged_raw[16];
static uint32_t      g_same_log_skip  = 0u;

static void tracker_reset(void)
{
    g_trk.active     = 0u;
    g_trk.miss_cnt   = 0u;
    g_trk.ema_valid  = 0u;
    g_trk.hist_cnt   = 0u;
    g_trk.hist_pos   = 0u;
    g_trk.locked_len = 0u;
    g_trk.locked_raw[0] = '\0';
    g_pref_center    = 1;
}

static int is_digit_ch(char c)  { return (c >= '0' && c <= '9'); }
static int is_letter_ch(char c) { return (c >= 'A' && c <= 'Z'); }

/* Format raw VN plate cleanly into <=12-char OSD string (e.g. 59A-853.53) */
static int format_vn_plate_osd(const char *raw, int len, char *out12)
{
    for (int i = 0; i < 12; i++) out12[i] = ' ';
    if (len <= 0) return 0;

    /* Check prefix: 2 digits + 1..2 letters (+ optional 1 series digit) */
    if (len >= 7 && len <= 9 && is_digit_ch(raw[0]) && is_digit_ch(raw[1]) && is_letter_ch(raw[2])) {
        int head_len = 3;
        int tail_len = len - 3;
        if (tail_len > 5) {
            /* e.g. 29MD12345 (len 9) or 59X112345 (len 9) or 29MD1234 (len 8) */
            if (is_letter_ch(raw[3]) || is_digit_ch(raw[3])) {
                head_len = 4;
                tail_len = len - 4;
            }
        } else if (len == 8 && is_letter_ch(raw[3])) {
            /* 29MD1234 -> 29MD-1234 */
            head_len = 4;
            tail_len = 4;
        }

        if (tail_len == 5 && head_len + 1 + 3 + 1 + 2 <= 12) {
            int p = 0;
            for (int i = 0; i < head_len; i++) out12[p++] = raw[i];
            out12[p++] = '-';
            out12[p++] = raw[head_len + 0];
            out12[p++] = raw[head_len + 1];
            out12[p++] = raw[head_len + 2];
            out12[p++] = '.';
            out12[p++] = raw[head_len + 3];
            out12[p++] = raw[head_len + 4];
            return p;
        }
        if (tail_len == 4 && head_len + 1 + 4 <= 12) {
            int p = 0;
            for (int i = 0; i < head_len; i++) out12[p++] = raw[i];
            out12[p++] = '-';
            for (int i = 0; i < 4; i++) out12[p++] = raw[head_len + i];
            return p;
        }
    }

    int n = (len > 12) ? 12 : len;
    for (int i = 0; i < n; i++) out12[i] = raw[i];
    return n;
}

static int hd_iou_pct(int ax0, int ay0, int ax1, int ay1,
                      int bx0, int by0, int bx1, int by1)
{
    int ix0 = (ax0 > bx0) ? ax0 : bx0;
    int iy0 = (ay0 > by0) ? ay0 : by0;
    int ix1 = (ax1 < bx1) ? ax1 : bx1;
    int iy1 = (ay1 < by1) ? ay1 : by1;
    if (ix1 <= ix0 || iy1 <= iy0) return 0;
    int inter = (ix1 - ix0) * (iy1 - iy0);
    int aa = (ax1 - ax0) * (ay1 - ay0);
    int ab = (bx1 - bx0) * (by1 - by0);
    int uni = aa + ab - inter;
    return (uni > 0) ? (inter * 100) / uni : 0;
}

static int iabs(int v) { return (v < 0) ? -v : v; }

static int str_eq_n(const char *a, const char *b, int n)
{
    for (int i = 0; i < n; i++) {
        if (a[i] != b[i]) return 0;
    }
    return a[n] == '\0' && b[n] == '\0';
}

/* Push new frame OCR read into 9-frame confidence-weighted per-char voter
 * with hysteresis anti-flicker lock (matches & surpasses MacBook PlateStabilizer) */
static int stabilizer_vote_update(const char *raw_str, int raw_len,
                                  uint16_t det_score, uint16_t ocr_conf,
                                  char *out_str)
{
    if (raw_len >= 6 && raw_len <= 10) {
        uint16_t w = (uint16_t)(16u + (ocr_conf >> 3) + (det_score >> 2));
        if (raw_len >= 7 && raw_len <= 9 &&
            is_digit_ch(raw_str[0]) && is_digit_ch(raw_str[1]) && is_letter_ch(raw_str[2])) {
            w = (uint16_t)(w + 28u);
        }
        uint8_t slot = g_trk.hist_pos;
        for (int k = 0; k < raw_len; k++) g_trk.hist_txt[slot][k] = raw_str[k];
        g_trk.hist_txt[slot][raw_len] = '\0';
        g_trk.hist_len[slot] = (uint8_t)raw_len;
        g_trk.hist_w[slot]   = w;
        g_trk.hist_pos = (uint8_t)((slot + 1u) % STAB_WIN);
        if (g_trk.hist_cnt < STAB_WIN) g_trk.hist_cnt++;
    }

    if (g_trk.hist_cnt == 0u) {
        for (int k = 0; k < raw_len; k++) out_str[k] = raw_str[k];
        out_str[raw_len] = '\0';
        return raw_len;
    }

    /* 1. Find dominant plate length in rolling 9-frame window (with lock hysteresis) */
    uint32_t len_w[12];
    uint8_t  len_n[12];
    for (int l = 0; l < 12; l++) { len_w[l] = 0u; len_n[l] = 0u; }
    for (uint8_t i = 0; i < g_trk.hist_cnt; i++) {
        uint8_t l = g_trk.hist_len[i];
        if (l >= 6u && l <= 10u) {
            len_w[l] += g_trk.hist_w[i];
            len_n[l]++;
        }
    }

    int best_L = (g_trk.locked_len >= 6u) ? (int)g_trk.locked_len : raw_len;
    uint32_t best_Lw = 0u;
    for (int l = 6; l <= 10; l++) {
        uint32_t eff_w = len_w[l];
        if ((uint8_t)l == g_trk.locked_len) eff_w = (eff_w * 5u) / 4u + 24u;
        if (eff_w > best_Lw) {
            best_Lw = eff_w;
            best_L  = l;
        }
    }

    /* 2. Per-character-position confidence-weighted majority vote across length==best_L */
    char consensus[16];
    uint32_t pos_best_w[16];
    uint32_t pos_lock_w[16];
    for (int p = 0; p < best_L; p++) {
        uint32_t cvote[128];
        for (int c = '0'; c <= 'Z'; c++) cvote[c] = 0u;
        for (uint8_t i = 0; i < g_trk.hist_cnt; i++) {
            if (g_trk.hist_len[i] == (uint8_t)best_L) {
                uint8_t ch = (uint8_t)g_trk.hist_txt[i][p];
                if (ch >= '0' && ch <= 'Z') cvote[ch] += g_trk.hist_w[i];
            }
        }
        char bc = '0';
        uint32_t bw = 0u;
        for (int c = '0'; c <= 'Z'; c++) {
            if (cvote[c] > bw) { bw = cvote[c]; bc = (char)c; }
        }
        consensus[p]  = bc;
        pos_best_w[p] = bw;
        if (g_trk.locked_len == (uint8_t)best_L) {
            uint8_t lch = (uint8_t)g_trk.locked_raw[p];
            pos_lock_w[p] = (lch >= '0' && lch <= 'Z') ? cvote[lch] : 0u;
        } else {
            pos_lock_w[p] = 0u;
        }
    }
    consensus[best_L] = '\0';

    /* 3. Hysteresis lock update: prevent back-and-forth oscillation on close digits */
    if (g_trk.locked_len == 0u) {
        if (len_n[best_L] >= 2u || (raw_len >= 7 && ocr_conf >= 176u)) {
            for (int p = 0; p <= best_L; p++) g_trk.locked_raw[p] = consensus[p];
            g_trk.locked_len = (uint8_t)best_L;
        } else {
            /* Wait 1 more frame (~60 ms) before flashing unconfirmed low-conf text */
            out_str[0] = '\0';
            return 0;
        }
    } else if (g_trk.locked_len == (uint8_t)best_L) {
        for (int p = 0; p < best_L; p++) {
            if (consensus[p] != g_trk.locked_raw[p]) {
                if (pos_best_w[p] > (pos_lock_w[p] * 5u) / 4u + 24u) {
                    g_trk.locked_raw[p] = consensus[p];
                }
            }
        }
    } else if (len_n[best_L] >= 3u) {
        for (int p = 0; p <= best_L; p++) g_trk.locked_raw[p] = consensus[p];
        g_trk.locked_len = (uint8_t)best_L;
    }

    int out_len = (int)g_trk.locked_len;
    for (int p = 0; p < out_len; p++) out_str[p] = g_trk.locked_raw[p];
    out_str[out_len] = '\0';
    return out_len;
}

static void gpio_init(void)
{
    reg_write(AE350_GPIO_BASE + GPIO_CHANNELDIR, LED_ALL);
    reg_write(AE350_GPIO_BASE + GPIO_DOUTSET, LED_ALL);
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
    reg_write(CNN_REG_STATUS, CNN_STATUS_DONE);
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

static void osd_push_dets(const lpr_det_t *dets, int n_det, uint32_t det_cyc, uint32_t ocr_cyc, int fmt_vn)
{
    if ((reg_read(VID_REG_STATUS) >> 16) != 0xCA56u) return;
    uint32_t n_show = (n_det > 4) ? 4u : (uint32_t)n_det;
    reg_write(VID_REG_OSD_NBOX, n_show);
    reg_write(VID_REG_OSD_STATS, (det_cyc + ocr_cyc) / 50000u);
    for (uint32_t i = 0; i < n_show; i++) {
        uint32_t slot = VID_REG_OSD_SLOT0 + i * 28u;
        char disp[12];
        uint32_t tlen;
        if (fmt_vn) {
            tlen = (uint32_t)format_vn_plate_osd(dets[i].text, (int)dets[i].text_len, disp);
        } else {
            tlen = dets[i].text_len;
            if (tlen > 12u) tlen = 12u;
            for (uint32_t k = 0; k < 12u; k++) disp[k] = (k < tlen) ? dets[i].text[k] : ' ';
        }
        reg_write(slot + 0u,  (((uint32_t)dets[i].y0) << 16) | ((uint32_t)dets[i].x0 & 0xFFFFu));
        reg_write(slot + 4u,  (((uint32_t)dets[i].y1) << 16) | ((uint32_t)dets[i].x1 & 0xFFFFu));
        reg_write(slot + 8u,  ((tlen & 0xFFu) << 8) | ((uint32_t)dets[i].score & 0xFFu));
        const uint8_t *t = (const uint8_t *)disp;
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
    uint32_t sharp = reg_read(VID_REG_SHARP);
    if ((sharp >> 16) == 0x5348u) {
        uart_puts(" sharp="); uart_put_u32(sharp & 3u);
    }
    uart_puts(" vote="); uart_put_u32(g_use_stabilizer);
    uart_puts(" fcnt="); uart_put_u32((vst >> 8) & 0xFFu);
    uart_puts(" weights="); uart_put_u32(g_weights_ready);
    uart_puts("\r\n");
}

static void uart_log_cam_dets(uint32_t fcnt, const lpr_det_t *dets, int n_det, uint32_t det_cyc, uint32_t ocr_cyc)
{
    if (n_det == 0) return;
    /* Throttle duplicate identical log lines so Terminal stays readable like MacBook history */
    if (dets[0].text_len > 0 && str_eq_n(dets[0].text, g_last_logged_raw, (int)dets[0].text_len)) {
        g_same_log_skip++;
        if ((g_same_log_skip & 7u) != 0u) return;
    } else {
        for (uint16_t k = 0; k < dets[0].text_len && k < 15u; k++) g_last_logged_raw[k] = dets[0].text[k];
        g_last_logged_raw[dets[0].text_len < 15u ? dets[0].text_len : 15u] = '\0';
        g_same_log_skip = 0u;
    }

    uart_puts("[CAM #"); uart_put_u32(fcnt);
    uart_puts("] det="); uart_put_u32((uint32_t)n_det);
    for (int i = 0; i < n_det; i++) {
        char disp[12];
        int dlen = format_vn_plate_osd(dets[i].text, (int)dets[i].text_len, disp);
        uart_puts(" | ");
        for (int k = 0; k < dlen; k++) uart_putc((uint8_t)disp[k]);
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
    int live_cam = (!send_uart) && native_hd;
    int center   = native_hd ? g_pref_center : 0;
    uint32_t pre_cyc = 0, det_cyc = 0, decode_cyc = 0;
    lpr_det_t dets[LPR_MAX_DETS];
    int16_t hx0[LPR_MAX_DETS], hy0[LPR_MAX_DETS], hx1[LPR_MAX_DETS], hy1[LPR_MAX_DETS];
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
        if (native_hd) {
            n_det = lpr_decode_plate_hd(ping, center, hx0, hy0, hx1, hy1, dets, LPR_MAX_DETS);
        } else {
            n_det = lpr_decode_plate_nms(ping, dets, LPR_MAX_DETS);
        }
        decode_cyc += ae350_rdcycle() - t2;
        if (n_det != 0) {
            if (live_cam) {
                /* Lock view consistency; upgrade wide->center when plate enters center zone */
                if (!center && hx0[0] >= 360 && hx1[0] <= 920 && hy0[0] >= 204 && hy1[0] <= 516)
                    g_pref_center = 1;
                else
                    g_pref_center = center;
            }
            break;
        }
        center = !center;
    }

    /* Live camera missed-frame hold (prevents 1-2 frame glare/shake from blinking OSD) */
    if (live_cam && g_use_stabilizer && n_det == 0) {
        reg_write(VID_REG_SNAPSHOT, 0u);
        if (g_trk.active && g_trk.locked_len >= 6u && g_trk.miss_cnt < 3u) {
            g_trk.miss_cnt++;
            g_trk.ema_valid = 0u;
            lpr_det_t hold;
            hold.x0 = g_trk.osd_x0;
            hold.y0 = g_trk.osd_y0;
            hold.x1 = g_trk.osd_x1;
            hold.y1 = g_trk.osd_y1;
            hold.score = g_trk.last_score;
            hold.text_len = g_trk.locked_len;
            for (uint8_t k = 0; k <= g_trk.locked_len; k++) hold.text[k] = g_trk.locked_raw[k];
            osd_push_dets(&hold, 1, det_cyc, 0u, 1);
            led_set(LED0_BIT | LED3_BIT);
            return;
        }
        tracker_reset();
        osd_push_dets(dets, 0, det_cyc, 0u, 1);
        led_set(LED0_BIT | LED3_BIT);
        return;
    }

    /* Stage A: Sub-pixel HD Bounding-Box Deadband + EMA Motion Smoothing */
    if (live_cam && g_use_stabilizer && n_det > 0) {
        int iou = g_trk.active ? hd_iou_pct(hx0[0], hy0[0], hx1[0], hy1[0],
                                            g_trk.hx0, g_trk.hy0, g_trk.hx1, g_trk.hy1) : 0;
        if (!g_trk.active || iou < 30) {
            if (iou < 15) tracker_reset();
            g_trk.active    = 1u;
            g_trk.miss_cnt  = 0u;
            g_trk.ema_valid = 0u;
            g_trk.hx0 = hx0[0]; g_trk.hy0 = hy0[0];
            g_trk.hx1 = hx1[0]; g_trk.hy1 = hy1[0];
        } else {
            g_trk.miss_cnt = 0u;
            int d0 = iabs(hx0[0] - g_trk.hx0);
            int d1 = iabs(hy0[0] - g_trk.hy0);
            int d2 = iabs(hx1[0] - g_trk.hx1);
            int d3 = iabs(hy1[0] - g_trk.hy1);
            int md = d0;
            if (d1 > md) md = d1;
            if (d2 > md) md = d2;
            if (d3 > md) md = d3;

            if (md <= 4) {
                /* Deadband: hold crop box 100% stationary against 1-cell jitter */
            } else if (md <= 24) {
                g_trk.hx0 = (int16_t)((3 * g_trk.hx0 + hx0[0] + 2) >> 2);
                g_trk.hy0 = (int16_t)((3 * g_trk.hy0 + hy0[0] + 2) >> 2);
                g_trk.hx1 = (int16_t)((3 * g_trk.hx1 + hx1[0] + 2) >> 2);
                g_trk.hy1 = (int16_t)((3 * g_trk.hy1 + hy1[0] + 2) >> 2);
            } else {
                g_trk.hx0 = (int16_t)((g_trk.hx0 + hx0[0] + 1) >> 1);
                g_trk.hy0 = (int16_t)((g_trk.hy0 + hy0[0] + 1) >> 1);
                g_trk.hx1 = (int16_t)((g_trk.hx1 + hx1[0] + 1) >> 1);
                g_trk.hy1 = (int16_t)((g_trk.hy1 + hy1[0] + 1) >> 1);
            }
            if (md > 14) g_trk.ema_valid = 0u;
        }
        hx0[0] = g_trk.hx0; hy0[0] = g_trk.hy0;
        hx1[0] = g_trk.hx1; hy1[0] = g_trk.hy1;
        dets[0].x0 = (int16_t)((g_trk.hx0 + 2) / 4);
        dets[0].y0 = (int16_t)((g_trk.hy0 + 1) / 3);
        dets[0].x1 = (int16_t)((g_trk.hx1 + 2) / 4);
        dets[0].y1 = (int16_t)((g_trk.hy1 + 1) / 3);
        if (dets[0].x1 > 319) dets[0].x1 = 319;
        if (dets[0].y1 > 239) dets[0].y1 = 239;
        g_trk.osd_x0 = dets[0].x0; g_trk.osd_y0 = dets[0].y0;
        g_trk.osd_x1 = dets[0].x1; g_trk.osd_y1 = dets[0].y1;
        g_trk.last_score = dets[0].score;
    }

    uint32_t t3 = ae350_rdcycle();
    uint32_t ocr_cyc_sum = 0;
    uint32_t pos = 20u;
    int n_out = 0;

    for (int i = 0; i < n_det; i++) {
        if (native_hd) lpr_hd_crop_160x48_px(frame, hx0[i], hy0[i], hx1[i], hy1[i], ping);
        else lpr_crop_resize_160x48_int8(img, dets[i].x0, dets[i].y0, dets[i].x1, dets[i].y1, ping);

        if (use_cpu) {
            uint32_t c0 = ae350_rdcycle();
            lpr_cnn_run_model_cpu(descs, weights, OCR_DESC_BASE, OCR_N_LAYERS, ping, pong);
            ocr_cyc_sum += ae350_rdcycle() - c0;
        } else {
            ocr_cyc_sum += cnn_fpga_run(OCR_DESC_BASE, OCR_N_LAYERS);
        }

        uint16_t ocr_conf = 0u;
        if (live_cam && g_use_stabilizer && i == 0) {
            /* Stage B: Temporal Q4 CTC Logit EMA across steady frames */
            int16_t cur_q4[60][32];
            lpr_ctc_unpack_q4(pong, cur_q4);
            if (!g_trk.ema_valid) {
                for (int t = 0; t < 60; t++)
                    for (int c = 0; c < 32; c++)
                        g_trk.ema_lg_q4[t][c] = cur_q4[t][c];
                g_trk.ema_valid = 1u;
            } else {
                for (int t = 0; t < 60; t++)
                    for (int c = 0; c < 32; c++)
                        g_trk.ema_lg_q4[t][c] = (int16_t)((6 * (int32_t)g_trk.ema_lg_q4[t][c]
                                                         + 10 * (int32_t)cur_q4[t][c] + 8) >> 4);
            }
            char raw_str[16];
            int raw_len = lpr_ctc_decode_q4_vn(g_trk.ema_lg_q4, 1, raw_str, 16, &ocr_conf);

            /* Stage C: 9-frame confidence-weighted per-char consensus + hysteresis */
            int stab_len = stabilizer_vote_update(raw_str, raw_len, dets[0].score, ocr_conf, dets[0].text);
            if (stab_len <= 0) continue;
            dets[0].text_len = (uint16_t)stab_len;
        } else {
            dets[i].text_len = (uint16_t)lpr_ctc_decode_vn(pong, dets[i].text, 16, &ocr_conf);
            if (live_cam && dets[i].text_len < 5u) continue;
        }

        if (n_out != i) dets[n_out] = dets[i];
        uint16_t *h = (uint16_t *)(resp + pos);
        h[0] = (uint16_t)dets[n_out].x0;
        h[1] = (uint16_t)dets[n_out].y0;
        h[2] = (uint16_t)dets[n_out].x1;
        h[3] = (uint16_t)dets[n_out].y1;
        h[4] = dets[n_out].score;
        h[5] = dets[n_out].text_len;
        for (int k = 0; k < 16; k++) resp[pos + 12u + (uint32_t)k] = (uint8_t)dets[n_out].text[k];
        pos += 28u;
        n_out++;
    }
    if (native_hd) reg_write(VID_REG_SNAPSHOT, 0u);
    uint32_t t4 = ae350_rdcycle();

    uint32_t *hdr = (uint32_t *)resp;
    hdr[0] = (uint32_t)n_out;
    hdr[1] = pre_cyc;
    hdr[2] = det_cyc;
    hdr[3] = ocr_cyc_sum;
    hdr[4] = decode_cyc + (t4 - t3);

    osd_push_dets(dets, n_out, det_cyc, ocr_cyc_sum, !send_uart);
    led_set(LED0_BIT | LED3_BIT);
    if (send_uart) {
        proto_send(cmd_echo, resp, pos);
    } else {
        uart_log_cam_dets(cam_fcnt, dets, n_out, det_cyc, ocr_cyc_sum);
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
            rw[0] = ddr3_selftest(65536u);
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
            tracker_reset();
            if ((reg_read(VID_REG_STATUS) >> 16) == 0xCA56u) {
                reg_write(VID_REG_CTRL, 0x06u);
                volatile uint8_t *vfb = (volatile uint8_t *)VID_FB_BASE;
                for (uint32_t i = 0; i < 76800u; i++) vfb[i] = rx[i];
            }
            run_lpr_pipeline(0, CMD_RUN_LPR, 1, 0u, 0);
            break;

        case CMD_RUN_LPR_CPU:
            g_last_hd_seq = 256u;
            tracker_reset();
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
    tracker_reset();
    g_weights_ready = try_autoload_weights_from_flash();
    if ((reg_read(VID_REG_STATUS) >> 16) == 0xCA56u) {
        reg_write(VID_REG_CTRL, 0x04u);
    }
    led_set(LED3_BIT);
    uart_puts("\r\n=== LPR RISC-V AE350 + FPGA GW5AST-138B (C Bare-Metal) ===\r\n");
    uart_log_status();
    uart_puts("[LPR-AE350] Ready (115200 8N1). s=status, 0..2=sharp, v=stabilizer, t=tpg.\r\n");

    for (;;) {
        if ((reg_read(UART_LSR) & UART_LSR_DR) != 0u) {
            uint8_t b0 = (uint8_t)(reg_read(UART_RBR_THR) & 0xFFu);
            if (b0 == 's' || b0 == 'S' || b0 == '?') {
                uart_log_status();
                continue;
            }
            if (b0 == 'v' || b0 == 'V') {
                g_use_stabilizer ^= 1u;
                tracker_reset();
                uart_log_status();
                continue;
            }
            if (b0 == 't' || b0 == 'T') {
                if ((reg_read(VID_REG_STATUS) >> 16) == 0xCA56u) {
                    reg_write(VID_REG_CTRL, reg_read(VID_REG_CTRL) ^ 0x08u);
                    uart_log_status();
                }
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

        if (g_weights_ready != 0u) {
            uint32_t vst = reg_read(VID_REG_STATUS);
            if (((vst >> 16) == 0xCA56u) && ((vst & 0x08u) != 0u)) {
                uint32_t fc = (vst >> 8) & 0xFFu;
                if (fc != g_last_frame_cnt) {
                    g_last_frame_cnt = fc;
                    reg_write(VID_REG_CTRL, (reg_read(VID_REG_CTRL) & 0x08u) | 0x04u);
                    int hd = (reg_read(VID_REG_SNAPSHOT) >> 16) == 0x4844u;
                    if (hd) {
                        if (!(vst & 16u) || !acquire_hd_frame()) continue;
                        fc = (reg_read(VID_REG_SNAPSHOT) >> 8) & 255u;
                        if (fc == g_last_hd_seq) {
                            reg_write(VID_REG_SNAPSHOT, 0u);
                            continue;
                        }
                        g_last_hd_seq = fc;
                    } else {
                        reg_write(VID_REG_CTRL, 0x05u);
                        volatile uint8_t *vfb = (volatile uint8_t *)VID_FB_BASE;
                        uint8_t *dst = (uint8_t *)DDR_IMG_320x240_ADDR;
                        for (uint32_t i = 0; i < 76800u; i++) dst[i] = vfb[i];
                        reg_write(VID_REG_CTRL, 0x04u);
                    }
                    run_lpr_pipeline(0, CMD_RUN_LPR, 0, fc, hd);
                }
            }
        }
    }
}
