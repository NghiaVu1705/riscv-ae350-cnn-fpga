/* =============================================================================
 * lpr_main.c — Complete Bare-Metal LPR Firmware for Gowin RISC-V AE350
 * Supports BOTH:
 *   - Hardware CNN Accelerator @ 0x0100_0000 (16x9 PE, 144 MACs/cycle)
 *   - Bit-exact INT8 CPU Baseline on AE350 (for speedup benchmarking)
 *   - Live mode: pinned RGB565 snapshot, center/wide detector, HD OCR crop,
 *     VN CTC decoder and independent box and text tracking.
 * ========================================================================== */
#include <stdint.h>
#include <stddef.h>
#include "ae350.h"
#include "lpr_core.h"

#ifdef __riscv
void *memset(void *dst, int value, size_t n)
{
    uint8_t *d = dst;
    while (n--) *d++ = (uint8_t)value;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dst;
}
#endif

/* UART2 framed binary protocol commands */
#define CMD_PING            0x01u
#define CMD_DDR_TEST        0x02u
#define CMD_LOAD_DESC       0x03u
#define CMD_LOAD_WEIGHTS    0x04u
#define CMD_RUN_LPR         0x05u
#define CMD_CRC_MEM         0x06u
#define CMD_RUN_CNN_RAW     0x07u
#define CMD_RUN_LPR_CPU     0x08u
#define CMD_SNAP_RUN        0x09u  /* pin HD frame, detect + OCR, return boxes + OCR tensor */
#define CMD_SNAP_ROI        0x0Au  /* stream BT.601 gray of a rectangle of the pinned frame */
#define CMD_SNAP_RELEASE    0x0Bu  /* unpin, resume live mode */

#define CMD_SNAP_INFO       0x0Cu  /* optional timing and firmware metadata while pinned */

/* PLL outputs 1 and 0 in gowin_pll_ae350.v. The OV5640 frame rate changes
 * with exposure, so it cannot serve as a time base for mcycle. */
#define CPU_CYCLES_PER_MS   400000u
#define CNN_CYCLES_PER_MS    50000u

#define DET_DESC_BASE       0
#define DET_N_LAYERS        6
#define OCR_DESC_BASE       6
#define OCR_N_LAYERS        7

#define STAB_WIN            9

typedef struct {
    uint8_t  active;
    uint8_t  miss_cnt;
    uint8_t  unreadable;
    uint8_t  ring_head;
    uint8_t  ring_fill;
    uint8_t  locked_len;
    int16_t  hx0, hy0, hx1, hy1;                 /* zero-lag OCR crop box (3px deadband) */
    int16_t  osd_hx0, osd_hy0, osd_hx1, osd_hy1; /* smooth OSD green display box */
    int16_t  osd_x0, osd_y0, osd_x1, osd_y1;
    uint16_t last_score;
    char     locked_raw[16];
    char     ring_txt[STAB_WIN][16];
    uint8_t  ring_len[STAB_WIN];
    uint16_t ring_w[STAB_WIN];
} lpr_tracker_t;

static uint32_t      g_cnn_timeouts;
static uint32_t      g_package_crc;
static uint32_t      g_weights_ready  = 0u;
static uint32_t      g_last_frame_cnt = 256u;
static uint32_t      g_last_hd_seq    = 256u;
static uint32_t      g_use_stabilizer = 1u;
static uint32_t      g_force_bsram    = 0u;
static uint32_t      g_dump_crop_once = 0u;
static uint32_t      g_capture_hold   = 0u;   /* 1 = PC capture session owns the pinned snapshot */
/* First two fields identify the response layout and the active package.
 * All timings below are raw counters. CMD_SNAP_RUN stays wire-compatible. */
typedef struct {
    uint32_t version, package_crc, cpu_khz, cnn_khz;
    uint32_t det_pre, det_cnn, det_decode, crop, ocr_cnn, ocr_decode;
    uint32_t det_reads, passes;
} snapshot_info_t;
static snapshot_info_t g_snapshot_info;
static uint32_t      g_period_frames  = 0u;   /* camera frames between two inferences */
static uint32_t      g_prev_inf_fcnt  = 0u;
static uint32_t      g_prev_inf_valid = 0u;
static uint32_t      g_last_total_ms  = 0u;
static uint32_t      g_capture_cyc    = 0u;   /* mcycle of the last PC command (capture timeout) */
/* Command payloads and responses live in DLM, not DDR: CPU reads from plain DDR were wrong for
 * every word with addr[3]=1 on bitstreams before the gw_ahb_ddr3.v read-address fix. */
static uint32_t      g_resp_dlm[2048];
static uint8_t       g_rx_small[256] __attribute__((aligned(4)));
static lpr_tracker_t g_trk;
static char          g_last_logged_raw[16];
static uint32_t      g_same_log_skip  = 0u;

static void evidence_clear(void)
{
    g_trk.unreadable    = 0u;
    g_trk.ring_head     = 0u;
    g_trk.ring_fill     = 0u;
    g_trk.locked_len    = 0u;
    g_trk.locked_raw[0] = '\0';
    for (int i = 0; i < STAB_WIN; i++) {
        g_trk.ring_txt[i][0] = '\0';
        g_trk.ring_len[i]    = 0u;
        g_trk.ring_w[i]      = 0u;
    }
}

static void tracker_reset(void)
{
    g_trk.active   = 0u;
    g_trk.miss_cnt = 0u;
    evidence_clear();
}

static int is_digit_ch(char c)  { return (c >= '0' && c <= '9'); }
static int is_letter_ch(char c) { return (c >= 'A' && c <= 'Z'); }
static int iabs(int v)          { return (v < 0) ? -v : v; }

/* Strict Vietnamese civil car & motorbike plate structure gate (7..10 chars) */
static int is_valid_vn_plate(const char *s, int len)
{
    if (len < 7 || len > 10) return 0;
    if (s[0] < '1' || s[0] > '9') return 0;
    if (!is_digit_ch(s[1])) return 0;
    if (!is_letter_ch(s[2])) return 0;
    int tail_start = 3;
    if (len == 8 && is_letter_ch(s[3])) {
        tail_start = 4; /* e.g. 29MD-1234 */
    } else if (len == 9) {
        if (!(is_digit_ch(s[3]) || is_letter_ch(s[3]))) return 0; /* 59X1-123.45 / 29MD-123.45 */
        tail_start = 4;
    } else if (len == 10) {
        if (!is_letter_ch(s[3]) || !is_digit_ch(s[4])) return 0; /* 29MD1-123.45 */
        tail_start = 5;
    }
    for (int i = tail_start; i < len; i++) {
        if (!is_digit_ch(s[i])) return 0;
    }
    return 1;
}

/* Format raw VN plate cleanly into <=12-char OSD string (e.g. 59A-853.53, 29MD1-123.45) */
static int format_vn_plate_osd(const char *raw, int len, char *out12)
{
    for (int i = 0; i < 12; i++) out12[i] = ' ';
    if (len <= 0) return 0;

    if (len >= 7 && len <= 10 && is_digit_ch(raw[0]) && is_digit_ch(raw[1]) && is_letter_ch(raw[2])) {
        int head_len = 3;
        int tail_len = len - 3;
        if (len == 10 && is_letter_ch(raw[3]) && is_digit_ch(raw[4])) {
            head_len = 5;
            tail_len = 5;
        } else if (tail_len > 5) {
            if (is_letter_ch(raw[3]) || is_digit_ch(raw[3])) {
                head_len = 4;
                tail_len = len - 4;
            }
        } else if (len == 8 && is_letter_ch(raw[3])) {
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

static int hd_cover_pct(int sx0, int sy0, int sx1, int sy1,
                        int bx0, int by0, int bx1, int by1)
{
    int ix0 = (sx0 > bx0) ? sx0 : bx0;
    int iy0 = (sy0 > by0) ? sy0 : by0;
    int ix1 = (sx1 < bx1) ? sx1 : bx1;
    int iy1 = (sy1 < by1) ? sy1 : by1;
    if (ix1 <= ix0 || iy1 <= iy0) return 0;
    int area_s = (sx1 - sx0) * (sy1 - sy0);
    return (area_s > 0) ? (((ix1 - ix0) * (iy1 - iy0) * 100) / area_s) : 0;
}

static int str_eq_n(const char *a, const char *b, int n)
{
    for (int i = 0; i < n; i++) {
        if (a[i] != b[i]) return 0;
    }
    return a[n] == '\0' && b[n] == '\0';
}

/* Count substitutions only between aligned strings. Never vote across lengths. */
static int text_distance(const char *a, const char *b, int n)
{
    int diff = 0;
    for (int i = 0; i < n; ++i) diff += a[i] != b[i];
    return diff;
}

/* The box is independent of the OCR lock. A lone read, even a confident
 * one, cannot publish a new plate or change a previously confirmed digit. */
static int stabilizer_vote_update(const char *raw, int len, uint16_t det_score,
                                  uint16_t conf_q4, char *out)
{
    int usable = is_valid_vn_plate(raw, len) && conf_q4 >= 128;
    int h = g_trk.ring_head;
    int prev = (h + STAB_WIN - 1) % STAB_WIN;
    int locked = g_trk.locked_len;

    /* A new card can replace another at exactly the same location. */
    if (usable && locked && (len != locked || text_distance(raw, g_trk.locked_raw, len) > 2)
            && g_trk.ring_len[prev] == len && str_eq_n(raw, g_trk.ring_txt[prev], len)) {
        evidence_clear();
        h = 1;
        g_trk.ring_fill = 1;
        g_trk.ring_len[0] = (uint8_t)len;
        g_trk.ring_w[0] = det_score + (conf_q4 >> 2);
        for (int k = 0; k <= len; ++k) g_trk.ring_txt[0][k] = raw[k];
        locked = 0;
    }
    g_trk.ring_len[h] = usable ? (uint8_t)len : 0;
    if (usable) {
        for (int k = 0; k <= len; ++k) g_trk.ring_txt[h][k] = raw[k];
        g_trk.ring_w[h] = det_score + (conf_q4 >> 2);
    }
    g_trk.ring_head = (uint8_t)((h + 1) % STAB_WIN);
    if (g_trk.ring_fill < STAB_WIN) ++g_trk.ring_fill;

    /* Neighbours of the strongest reading form the vote. Two unrelated
     * strings with the same length must not produce a synthetic plate. */
    int anchor = -1, best = 0, best_weight = 0;
    for (int i = 0; i < g_trk.ring_fill; ++i) {
        int n = g_trk.ring_len[i];
        if (!n) continue;
        int votes = 0, weight = 0;
        for (int j = 0; j < g_trk.ring_fill; ++j) {
            if (g_trk.ring_len[j] == n &&
                text_distance(g_trk.ring_txt[i], g_trk.ring_txt[j], n) <= 2) {
                ++votes;
                weight += g_trk.ring_w[j];
            }
        }
        if (votes > best || (votes == best && weight > best_weight)) {
            best = votes;
            best_weight = weight;
            anchor = i;
        }
    }

    if (best >= 2) {
        int n = g_trk.ring_len[anchor];
        char candidate[16];
        int complete = 1;
        for (int k = 0; k < n; ++k) {
            int counts[43] = {0};  /* ASCII '0'..'Z' */
            int most = 0;
            char winner = 0;
            for (int i = 0; i < g_trk.ring_fill; ++i) {
                if (g_trk.ring_len[i] != n ||
                    text_distance(g_trk.ring_txt[anchor], g_trk.ring_txt[i], n) > 2) continue;
                char c = g_trk.ring_txt[i][k];
                int count = ++counts[c - '0'];
                if (count > most) { most = count; winner = c; }
            }
            if (most < 2 || most * 2 <= best) complete = 0;
            if (locked == n && winner != g_trk.locked_raw[k] &&
                most < counts[g_trk.locked_raw[k] - '0'] + 2) complete = 0;
            candidate[k] = winner;
        }
        candidate[n] = 0;
        if (complete && usable && n == len && text_distance(candidate, raw, n) <= 2 &&
            is_valid_vn_plate(candidate, n)) {
            for (int k = 0; k <= n; ++k) g_trk.locked_raw[k] = candidate[k];
            g_trk.locked_len = (uint8_t)n;
        }
    }
    if (g_trk.locked_len) {
        if (usable && len == g_trk.locked_len && text_distance(raw, g_trk.locked_raw, len) <= 2)
            g_trk.unreadable = 0;
        else if (++g_trk.unreadable >= 5)
            evidence_clear();
    }
    for (int k = 0; k <= g_trk.locked_len; ++k) out[k] = g_trk.locked_raw[k];
    return g_trk.locked_len;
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

/* A broken UART packet must never stall standalone recognition. */
static int uart_receive(uint8_t *dst, uint32_t len)
{
    for (uint32_t i = 0; i < len; ++i) {
        uint32_t start = ae350_rdcycle();
        while (!(reg_read(UART_LSR) & UART_LSR_DR)) {
            if ((uint32_t)(ae350_rdcycle() - start) >= 200000000u) return 0;
        }
        dst[i] = (uint8_t)reg_read(UART_RBR_THR);
    }
    return 1;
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
    /* Order feature-map stores before starting the hardware owner. */
    __asm__ volatile ("" ::: "memory");
    uint32_t start = ae350_rdcycle();
    reg_write(CNN_REG_STATUS, CNN_STATUS_DONE);
    reg_write(CNN_REG_DESC_BASE, desc_base);
    reg_write(CNN_REG_N_LAYER, n_layer);
    reg_write(CNN_REG_CTRL, 1u);
    while ((reg_read(CNN_REG_STATUS) & CNN_STATUS_DONE) == 0u) {
        if ((uint32_t)(ae350_rdcycle() - start) >= 400000000u) {
            reg_write(CNN_REG_CTRL, 2u);
            ++g_cnn_timeouts;
            return 0;
        }
    }
    __asm__ volatile ("" ::: "memory");
    return reg_read(CNN_REG_CYCLE_CNT);
}

#define OCR_PIXELS (48 * 160)
typedef struct {
    char text[16];
    uint16_t conf;
    uint16_t crc;
    int len, top, bottom, rotated;
} ocr_read_t;

/* Use the two independent CTC rows as orientation evidence. In particular
 * a reversed five-digit suffix often looks like a plausible province code. */
static void decode_ocr(int8_t *pong, int capture, ocr_read_t *result)
{
    int16_t logits[60][32];
    lpr_ctc_unpack_q4(pong, logits);
    int count[2] = {0, 0};
    int prev = -1;
    for (int t = 0; t < 60; ++t) {
        int best = 0;
        for (int c = 1; c < 32; ++c)
            if (logits[t][c] > logits[t][best]) best = c;
        if (best != 31 && best != prev) ++count[t / 30];
        prev = best;
    }
    result->top = count[0];
    result->bottom = count[1];
    result->len = lpr_ctc_decode_q4_vn(logits, 1, result->text, 16, &result->conf);
    result->crc = capture ? lpr_crc16((const uint8_t *)pong, 3840u) : 0;
}

static uint32_t run_ocr(int8_t *ping, int8_t *pong, const lpr_layer_desc_t *descs,
                        const uint32_t *weights, int use_cpu, int hd, int capture,
                        int8_t *preview, ocr_read_t *result, uint32_t *decode_cycles)
{
    uint32_t cycles = 0;
    /* CNN overwrites ping. Keep an independent copy in DLM for a possible
     * half-turn, so retries never require a second read of the DDR image. */
    if (preview)
        for (int p = 0; p < OCR_PIXELS; ++p) preview[p] = ping[p];
    for (int turn = 0; turn <= hd; ++turn) {
        if (turn)
            for (int p = 0; p < OCR_PIXELS; ++p) ping[p] = preview[OCR_PIXELS - 1 - p];
        if (use_cpu) {
            uint32_t start = ae350_rdcycle();
            lpr_cnn_run_model_cpu(descs, weights, OCR_DESC_BASE, OCR_N_LAYERS, ping, pong);
            cycles += ae350_rdcycle() - start;
        } else {
            uint32_t elapsed = cnn_fpga_run(OCR_DESC_BASE, OCR_N_LAYERS);
            if (!elapsed) {
                if (!turn) *result = (ocr_read_t){0};
                return cycles;
            }
            cycles += elapsed;
        }
        ocr_read_t read = {0};
        read.rotated = turn;
        uint32_t before_decode = ae350_rdcycle();
        decode_ocr(pong, capture, &read);
        if (decode_cycles) *decode_cycles += ae350_rdcycle() - before_decode;
        int valid = is_valid_vn_plate(read.text, read.len);
        if (!turn) {
            *result = read;
            if (!hd || read.bottom < 2 || read.top < 3 ||
                (valid && read.top <= 4 && read.bottom >= 4)) break;
        } else if (valid && read.top >= 3 && read.top <= 4 && read.bottom >= 4 &&
                   read.bottom <= 5 && read.conf >= 320 &&
                   (!is_valid_vn_plate(result->text, result->len) || read.conf > result->conf + 64)) {
            *result = read;
            for (int p = 0; p < OCR_PIXELS / 2; ++p) {
                int8_t tmp = preview[p];
                preview[p] = preview[OCR_PIXELS - 1 - p];
                preview[OCR_PIXELS - 1 - p] = tmp;
            }
        }
    }
    return cycles;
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
    reg_write(VID_REG_OSD_STATS, (det_cyc + ocr_cyc) / CNN_CYCLES_PER_MS);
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
    reg_write(VID_REG_OSD_NBOX, n_show);
}

static uint32_t try_autoload_weights_from_flash(void)
{
    const volatile uint32_t *fl = (const volatile uint32_t *)FLASH_LPRW_BASE;
    if (fl[0] != LPRW_MAGIC_U32) return 0u;
    uint32_t desc_off = fl[3];
    uint32_t data_off = fl[4];
    uint32_t total_b  = fl[5];
    if (fl[1] != 0x00020100u || fl[2] != 13u || desc_off != 64u || data_off != 480u ||
        total_b <= data_off || total_b > data_off + 262144u || (total_b & 3u)) return 0u;
    /* LPRW CRC32 covers the model table, descriptors and quantized data. */
    uint32_t crc = ~0u;
    for (uint32_t j = 8; j < total_b / 4; ++j) {
        crc ^= fl[j];
        for (int k = 0; k < 32; ++k)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    if (~crc != fl[6]) return 0u;
    g_package_crc = fl[6];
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
    uart_puts(" fb="); uart_puts(g_force_bsram ? "bsram" : "hd");
    uint32_t sharp = reg_read(VID_REG_SHARP);
    if ((sharp >> 16) == 0x5348u) {
        uart_puts(" sharp="); uart_put_u32(sharp & 3u);
    }
    uart_puts(" vote="); uart_put_u32(g_use_stabilizer);
    uart_puts(" fcnt="); uart_put_u32((vst >> 8) & 0xFFu);
    uart_puts(" weights="); uart_put_u32(g_weights_ready);
    uart_puts(" LPRW="); uart_put_hex32(g_package_crc);
    uart_puts(" cnn_timeouts="); uart_put_u32(g_cnn_timeouts);
    uart_puts("\r\n");
}

static void uart_dump_ocr_crop_ascii(const int8_t *ocr_in_160x48,
                                     int hx0, int hy0, int hx1, int hy1,
                                     int used_center, const char *raw_str,
                                     const char *stab_str, uint16_t conf_q4)
{
    static const char ramp[] = "@#%*+=-:. "; /* dark character ink '@' -> bright plate ' ' */
    int gmin = 255, gmax = 0;
    uint32_t gsum = 0u;
    for (int i = 0; i < 160 * 48; i++) {
        int g = (int)((uint8_t)ocr_in_160x48[i] ^ 0x80u);
        if (g < gmin) gmin = g;
        if (g > gmax) gmax = g;
        gsum += (uint32_t)g;
    }
    uart_puts("\r\n--- [OCR 160x48 CROP PREVIEW] view=");
    uart_puts(used_center ? "center640" : "wide1280");
    uart_puts(" hd=("); uart_put_u32((uint32_t)hx0);
    uart_putc(',');     uart_put_u32((uint32_t)hy0);
    uart_puts(")-(");   uart_put_u32((uint32_t)hx1);
    uart_putc(',');     uart_put_u32((uint32_t)hy1);
    uart_puts(") ");    uart_put_u32((uint32_t)(hx1 - hx0));
    uart_putc('x');     uart_put_u32((uint32_t)(hy1 - hy0));
    uart_puts(" gray=["); uart_put_u32((uint32_t)gmin);
    uart_puts("..");      uart_put_u32(gsum / (160u * 48u));
    uart_puts("..");      uart_put_u32((uint32_t)gmax);
    uart_puts("] raw=");  uart_puts(raw_str);
    uart_puts(" stab=");  uart_puts(stab_str);
    uart_puts(" m=");     uart_put_u32((uint32_t)(conf_q4 >> 4));
    uart_puts(" ---\r\n");

    int span = (gmax > gmin) ? (gmax - gmin) : 1;
    for (int y = 0; y < 48; y += 2) {
        for (int x = 0; x < 160; x += 2) {
            int g0 = (int)((uint8_t)ocr_in_160x48[y * 160 + x] ^ 0x80u);
            int g1 = (int)((uint8_t)ocr_in_160x48[y * 160 + x + 1] ^ 0x80u);
            int g2 = (int)((uint8_t)ocr_in_160x48[(y + 1) * 160 + x] ^ 0x80u);
            int g3 = (int)((uint8_t)ocr_in_160x48[(y + 1) * 160 + x + 1] ^ 0x80u);
            int g  = (g0 + g1 + g2 + g3 + 2) >> 2;
            int idx = ((g - gmin) * 9) / span;
            if (idx < 0) idx = 0;
            if (idx > 9) idx = 9;
            uart_putc((uint8_t)ramp[idx]);
        }
        uart_puts("\r\n");
    }
}

static void uart_log_cam_dets(uint32_t fcnt, const lpr_det_t *dets, int n_det,
                              const char *raw0, int used_center,
                              int hx0, int hy0, int hx1, int hy1,
                              uint32_t det_cyc, uint32_t ocr_cyc)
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
    uart_puts(used_center ? " C] " : " W] ");
    for (int i = 0; i < n_det; i++) {
        char disp[12];
        int dlen = format_vn_plate_osd(dets[i].text, (int)dets[i].text_len, disp);
        if (i > 0) uart_puts(" | ");
        for (int k = 0; k < dlen; k++) uart_putc((uint8_t)disp[k]);
        if (i == 0 && raw0 && raw0[0] != '\0' &&
            !str_eq_n(dets[0].text, raw0, (int)dets[0].text_len)) {
            uart_puts(" [raw="); uart_puts(raw0); uart_putc(']');
        }
        uart_puts(" hd=("); uart_put_u32((uint32_t)hx0);
        uart_putc(',');     uart_put_u32((uint32_t)hy0);
        uart_puts(")-(");   uart_put_u32((uint32_t)hx1);
        uart_putc(',');     uart_put_u32((uint32_t)hy1);
        uart_puts(") sc="); uart_put_u32(dets[i].score);
    }
    uart_puts(" | cnn="); uart_put_u32((det_cyc + ocr_cyc) / CNN_CYCLES_PER_MS);
    uart_puts("ms total="); uart_put_u32(g_last_total_ms);
    uart_puts("ms T="); uart_put_u32(g_period_frames);
    uart_puts("f rd="); uart_put_u32(lpr_hd_reads / 1000u);
    uart_puts("k\r\n");
}

/* Native-HD plate detection: 640x360 center view, then full 1280x720 view when the plate is
 * missing or near the center-crop border. Shared by live mode and the PC capture tool. */
static int detect_native_hd(const volatile uint16_t *frame, int8_t *ping, int8_t *pong,
                            const lpr_layer_desc_t *descs, const uint32_t *weights, int use_cpu,
                            lpr_det_t *dets, int16_t *hx0, int16_t *hy0, int16_t *hx1, int16_t *hy1,
                            int *used_center, uint32_t *pre_cyc, uint32_t *det_cyc, uint32_t *decode_cyc)
{
    uint32_t t0 = ae350_rdcycle();
    lpr_hd_detector_input(frame, ping, 1);
    uint32_t t1 = ae350_rdcycle();
    *pre_cyc += t1 - t0;
    if (use_cpu) {
        lpr_cnn_run_model_cpu(descs, weights, DET_DESC_BASE, DET_N_LAYERS, ping, pong);
        *det_cyc += ae350_rdcycle() - t1;
    } else {
        uint32_t elapsed = cnn_fpga_run(DET_DESC_BASE, DET_N_LAYERS);
        if (!elapsed) return 0;
        *det_cyc += elapsed;
    }
    uint32_t t2 = ae350_rdcycle();
    int n_det = lpr_decode_plate_hd(ping, 1, hx0, hy0, hx1, hy1, dets, LPR_MAX_DETS);
    *decode_cyc += ae350_rdcycle() - t2;
    *used_center = (n_det > 0) ? 1 : 0;

    /* A fully visible center detection has twice the spatial resolution.
     * Do not trade it for a larger, looser crop of the same object. */
    /* Keep a 16-pixel HD margin even for high-confidence boxes.
     * A strong, already padded box safely inside the center view does not
     * need a second 81,920-pixel scan. Weak or clipped boxes still do. */
    int guard_x = (n_det && dets[0].score >= 217u) ? 16 : 32;
    int need_wide = !n_det || hx0[0] <= 320 + guard_x || hx1[0] >= 960 - guard_x ||
                    hy0[0] <= 200 || hy1[0] >= 520;
    if (!need_wide) return n_det;

    lpr_det_t w_dets[LPR_MAX_DETS];
    int16_t wx0[LPR_MAX_DETS], wy0[LPR_MAX_DETS], wx1[LPR_MAX_DETS], wy1[LPR_MAX_DETS];
    uint32_t tw0 = ae350_rdcycle();
    lpr_hd_detector_input(frame, ping, 0);
    uint32_t tw1 = ae350_rdcycle();
    *pre_cyc += tw1 - tw0;
    if (use_cpu) {
        lpr_cnn_run_model_cpu(descs, weights, DET_DESC_BASE, DET_N_LAYERS, ping, pong);
        *det_cyc += ae350_rdcycle() - tw1;
    } else {
        uint32_t elapsed = cnn_fpga_run(DET_DESC_BASE, DET_N_LAYERS);
        if (!elapsed) return n_det;
        *det_cyc += elapsed;
    }
    uint32_t tw2 = ae350_rdcycle();
    int nw = lpr_decode_plate_hd(ping, 0, wx0, wy0, wx1, wy1, w_dets, LPR_MAX_DETS);
    *decode_cyc += ae350_rdcycle() - tw2;

    if (n_det == 0) {
        for (int k = 0; k < nw; k++) {
            dets[k] = w_dets[k];
            hx0[k] = wx0[k]; hy0[k] = wy0[k];
            hx1[k] = wx1[k]; hy1[k] = wy1[k];
        }
        *used_center = 0;
        return nw;
    }
    int cw = hx1[0] - hx0[0];
    int ch = hy1[0] - hy0[0];
    for (int k = 0; k < nw; k++) {
        if (hd_cover_pct(hx0[0], hy0[0], hx1[0], hy1[0], wx0[k], wy0[k], wx1[k], wy1[k]) >= 55) {
            int ww = wx1[k] - wx0[k];
            int wh = wy1[k] - wy0[k];
            if ((ww > cw + 18 || wh > ch + 14) &&
                w_dets[k].score + 24 >= dets[0].score) {
                dets[0] = w_dets[k];
                hx0[0] = wx0[k]; hy0[0] = wy0[k];
                hx1[0] = wx1[k]; hy1[0] = wy1[k];
                *used_center = 0;
                return 1;
            }
        }
    }
    return n_det;
}

static uint32_t cycles_to_ms(uint32_t cyc)
{
    return cyc / CPU_CYCLES_PER_MS;
}

static void run_lpr_pipeline(int use_cpu, uint8_t cmd_echo, int send_uart, uint32_t cam_fcnt, int native_hd)
{
    uint32_t t_entry = ae350_rdcycle();
    lpr_hd_reads = 0u;
    if (!send_uart && native_hd) {
        uint32_t df = (cam_fcnt - g_prev_inf_fcnt) & 0xFFu;
        g_period_frames = (g_prev_inf_valid && df > 0u && df < 64u) ? df : 0u;
        g_prev_inf_fcnt  = cam_fcnt;
        g_prev_inf_valid = 1u;
    }
    const uint8_t *img = (const uint8_t *)DDR_IMG_320x240_ADDR;
    uint8_t *resp      = (uint8_t *)g_resp_dlm;
    int8_t *ping       = (int8_t *)(use_cpu ? DDR_CPU_PING_ADDR : CNN_PING_RAM_BASE);
    int8_t *pong       = (int8_t *)(use_cpu ? DDR_CPU_PONG_ADDR : CNN_PONG_RAM_BASE);
    const lpr_layer_desc_t *descs = (const lpr_layer_desc_t *)CNN_DESC_RAM_BASE;
    const uint32_t *weights       = (const uint32_t *)CNN_WEIGHT_RAM_BASE;

    led_set(LED0_BIT | LED1_BIT);

    const volatile uint16_t *frame = (const volatile uint16_t *)VID_HD_FRAME_BASE;
    int live_cam    = !send_uart;
    int used_center = 0;
    uint32_t pre_cyc = 0, det_cyc = 0, decode_cyc = 0;
    lpr_det_t dets[LPR_MAX_DETS];
    int16_t hx0[LPR_MAX_DETS], hy0[LPR_MAX_DETS], hx1[LPR_MAX_DETS], hy1[LPR_MAX_DETS];
    int n_det = 0;

    if (!native_hd) {
        uint32_t t0 = ae350_rdcycle();
        lpr_resize_320x240_to_160x128_int8(img, ping);
        uint32_t t1 = ae350_rdcycle();
        pre_cyc += t1 - t0;
        if (use_cpu) {
            lpr_cnn_run_model_cpu(descs, weights, DET_DESC_BASE, DET_N_LAYERS, ping, pong);
            det_cyc += ae350_rdcycle() - t1;
        } else {
            det_cyc += cnn_fpga_run(DET_DESC_BASE, DET_N_LAYERS);
        }
        uint32_t t2 = ae350_rdcycle();
        if (use_cpu || det_cyc) n_det = lpr_decode_plate_nms(ping, dets, LPR_MAX_DETS);
        decode_cyc += ae350_rdcycle() - t2;
        for (int k = 0; k < n_det; k++) {
            hx0[k] = (int16_t)(dets[k].x0 * 4);
            hy0[k] = (int16_t)(dets[k].y0 * 3);
            hx1[k] = (int16_t)(dets[k].x1 * 4);
            hy1[k] = (int16_t)(dets[k].y1 * 3);
        }
    } else {
        n_det = detect_native_hd(frame, ping, pong, descs, weights, use_cpu, dets,
                                 hx0, hy0, hx1, hy1, &used_center,
                                 &pre_cyc, &det_cyc, &decode_cyc);
    }

    /* Stage A: Target-Locked Spatial Association + Short Dropout Hold */
    if (live_cam && g_use_stabilizer) {
        int matched_det = -1;
        if (g_trk.active && n_det > 0) {
            int best_iou = 0;
            for (int k = 0; k < n_det; k++) {
                int iou = hd_iou_pct(hx0[k], hy0[k], hx1[k], hy1[k],
                                     g_trk.hx0, g_trk.hy0, g_trk.hx1, g_trk.hy1);
                if (iou > best_iou) {
                    best_iou    = iou;
                    matched_det = k;
                }
            }
            if (best_iou < 20) matched_det = -1;
        }

        /* Hold brief detector gaps even before the first good OCR result.
         * A weak unrelated candidate cannot steal the track in a single frame. */
        int weak_switch = g_trk.active && n_det && matched_det < 0 && dets[0].score < 165u;
        if (!n_det || (weak_switch && !g_trk.miss_cnt)) {
            if (native_hd) reg_write(VID_REG_SNAPSHOT, 0u);
            if (g_trk.active && g_trk.miss_cnt < 3u) {
                ++g_trk.miss_cnt;
                lpr_det_t hold = {g_trk.osd_x0, g_trk.osd_y0, g_trk.osd_x1, g_trk.osd_y1,
                                  g_trk.last_score, g_trk.locked_len, {0}};
                for (int k = 0; k < g_trk.locked_len; ++k) hold.text[k] = g_trk.locked_raw[k];
                osd_push_dets(&hold, 1, det_cyc, 0u, 1);
            } else {
                tracker_reset();
                osd_push_dets(dets, 0, det_cyc, 0u, 1);
            }
            led_set(LED0_BIT | LED3_BIT);
            return;
        }
        if (g_trk.active && matched_det < 0) tracker_reset();

        if (matched_det > 0) {
            lpr_det_t td = dets[0]; dets[0] = dets[matched_det]; dets[matched_det] = td;
            int16_t s;
            s = hx0[0]; hx0[0] = hx0[matched_det]; hx0[matched_det] = s;
            s = hy0[0]; hy0[0] = hy0[matched_det]; hy0[matched_det] = s;
            s = hx1[0]; hx1[0] = hx1[matched_det]; hx1[matched_det] = s;
            s = hy1[0]; hy1[0] = hy1[matched_det]; hy1[matched_det] = s;
        }

        /* Zero-lag OCR crop box (3px deadband when still; instant follow when moving!) */
        if (!g_trk.active) {
            g_trk.active   = 1u;
            g_trk.miss_cnt = 0u;
            g_trk.hx0 = hx0[0]; g_trk.hy0 = hy0[0];
            g_trk.hx1 = hx1[0]; g_trk.hy1 = hy1[0];
            g_trk.osd_hx0 = hx0[0]; g_trk.osd_hy0 = hy0[0];
            g_trk.osd_hx1 = hx1[0]; g_trk.osd_hy1 = hy1[0];
        } else {
            g_trk.miss_cnt = 0u;
            int md = iabs(hx0[0] - g_trk.hx0);
            int d1 = iabs(hy0[0] - g_trk.hy0);
            int d2 = iabs(hx1[0] - g_trk.hx1);
            int d3 = iabs(hy1[0] - g_trk.hy1);
            if (d1 > md) md = d1;
            if (d2 > md) md = d2;
            if (d3 > md) md = d3;
            int w = hx1[0] - hx0[0], h = hy1[0] - hy0[0];
            int dx = iabs(hx0[0] + hx1[0] - g_trk.hx0 - g_trk.hx1);
            int dy = iabs(hy0[0] + hy1[0] - g_trk.hy0 - g_trk.hy1);
            if (md > 3 && dx < w / 6 && dy < h / 6 && md < w / 5) {
                /* Average detector size jitter, never lag a moving target. */
                g_trk.hx0 = (g_trk.hx0 + hx0[0] + 1) >> 1;
                g_trk.hy0 = (g_trk.hy0 + hy0[0] + 1) >> 1;
                g_trk.hx1 = (g_trk.hx1 + hx1[0] + 1) >> 1;
                g_trk.hy1 = (g_trk.hy1 + hy1[0] + 1) >> 1;
            } else if (md > 3) {
                g_trk.hx0 = hx0[0]; g_trk.hy0 = hy0[0];
                g_trk.hx1 = hx1[0]; g_trk.hy1 = hy1[0];
            }

            /* Separate smooth OSD green display box (5px deadband + gentle 1/2 glide) */
            int omd = iabs(hx0[0] - g_trk.osd_hx0);
            int od1 = iabs(hy0[0] - g_trk.osd_hy0);
            int od2 = iabs(hx1[0] - g_trk.osd_hx1);
            int od3 = iabs(hy1[0] - g_trk.osd_hy1);
            if (od1 > omd) omd = od1;
            if (od2 > omd) omd = od2;
            if (od3 > omd) omd = od3;
            if (omd > 5 && omd <= 40) {
                g_trk.osd_hx0 = (int16_t)((g_trk.osd_hx0 + hx0[0] + 1) >> 1);
                g_trk.osd_hy0 = (int16_t)((g_trk.osd_hy0 + hy0[0] + 1) >> 1);
                g_trk.osd_hx1 = (int16_t)((g_trk.osd_hx1 + hx1[0] + 1) >> 1);
                g_trk.osd_hy1 = (int16_t)((g_trk.osd_hy1 + hy1[0] + 1) >> 1);
            } else if (omd > 40) {
                g_trk.osd_hx0 = hx0[0]; g_trk.osd_hy0 = hy0[0];
                g_trk.osd_hx1 = hx1[0]; g_trk.osd_hy1 = hy1[0];
            }
        }
        hx0[0] = g_trk.hx0; hy0[0] = g_trk.hy0;
        hx1[0] = g_trk.hx1; hy1[0] = g_trk.hy1;
        dets[0].x0 = (int16_t)((g_trk.osd_hx0 + 2) / 4);
        dets[0].y0 = (int16_t)((g_trk.osd_hy0 + 1) / 3);
        dets[0].x1 = (int16_t)((g_trk.osd_hx1 + 2) / 4);
        dets[0].y1 = (int16_t)((g_trk.osd_hy1 + 1) / 3);
        if (dets[0].x1 > 319) dets[0].x1 = 319;
        if (dets[0].y1 > 239) dets[0].y1 = 239;
        g_trk.osd_x0 = dets[0].x0; g_trk.osd_y0 = dets[0].y0;
        g_trk.osd_x1 = dets[0].x1; g_trk.osd_y1 = dets[0].y1;
        g_trk.last_score = dets[0].score;
        /* Keep primary tracked plate clean on OSD without spurious secondary flickers */
        n_det = 1;
    }

    uint32_t t3 = ae350_rdcycle();
    uint32_t ocr_cyc_sum = 0;
    uint32_t pos = 20u;
    int n_out = 0;
    char raw0_log[16];
    raw0_log[0] = '\0';

    for (int i = 0; i < n_det; i++) {
        int8_t crop_preview[48 * 160];
        int want_dump = (!send_uart) && (i == 0) && (g_dump_crop_once != 0u);
        if (native_hd) lpr_hd_crop_160x48_px(frame, hx0[i], hy0[i], hx1[i], hy1[i], ping);
        else lpr_crop_resize_160x48_int8(img, hx0[i]/4, hy0[i]/3, hx1[i]/4, hy1[i]/3, ping);
        ocr_read_t read;
        ocr_cyc_sum += run_ocr(ping, pong, descs, weights, use_cpu, native_hd, 0,
                               (native_hd || want_dump) ? crop_preview : NULL, &read, NULL);
        const char *raw_str = read.text;
        int raw_len = read.len;
        uint16_t ocr_conf = read.conf;
        if (i == 0) {
            for (int k = 0; k <= raw_len; k++) raw0_log[k] = raw_str[k];
        }

        if (live_cam && g_use_stabilizer && i == 0) {
            int stab_len = stabilizer_vote_update(raw_str, raw_len, dets[0].score, ocr_conf, dets[0].text);
            if (stab_len <= 0) {
                dets[0].text[0]  = '\0';
                dets[0].text_len = 0u;
            } else {
                dets[0].text_len = (uint16_t)stab_len;
            }
        } else {
            for (int k = 0; k <= raw_len; k++) dets[i].text[k] = raw_str[k];
            dets[i].text_len = (uint16_t)raw_len;
        }

        if (want_dump) {
            g_dump_crop_once = 0u;
            uart_dump_ocr_crop_ascii(crop_preview, hx0[0], hy0[0], hx1[0], hy1[0],
                                     used_center, raw_str, dets[0].text, ocr_conf);
        }

        if (n_out != i) dets[n_out] = dets[i];
        uint16_t *h = (uint16_t *)(resp + pos);
        h[0] = (uint16_t)dets[n_out].x0;
        h[1] = (uint16_t)dets[n_out].y0;
        h[2] = (uint16_t)dets[n_out].x1;
        h[3] = (uint16_t)dets[n_out].y1;
        h[4] = dets[n_out].score;
        h[5] = dets[n_out].text_len;
        for (int k = 0; k < 16; k++) resp[pos + 12u + (uint32_t)k] = k < dets[n_out].text_len ? (uint8_t)dets[n_out].text[k] : 0u;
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

    g_last_total_ms = cycles_to_ms(ae350_rdcycle() - t_entry);
    osd_push_dets(dets, n_out, det_cyc, ocr_cyc_sum, !send_uart);
    led_set(LED0_BIT | LED3_BIT);
    if (send_uart) {
        proto_send(cmd_echo, resp, pos);
    } else {
        int lx0 = (n_out > 0) ? hx0[0] : 0;
        int ly0 = (n_out > 0) ? hy0[0] : 0;
        int lx1 = (n_out > 0) ? hx1[0] : 0;
        int ly1 = (n_out > 0) ? hy1[0] : 0;
        uart_log_cam_dets(cam_fcnt, dets, n_out, raw0_log, used_center,
                          lx0, ly0, lx1, ly1, det_cyc, ocr_cyc_sum);
    }
}

/* ---------------------------------------------------------------------------
 * PC capture session (Compilation_Tools/board_capture.py): returns the exact
 * pixels and OCR tensor the board sees so the PC can tell RTL / firmware /
 * camera faults apart.
 * ------------------------------------------------------------------------ */
static void proto_stream_begin(uint8_t cmd, uint32_t len, uint16_t *crc)
{
    uint16_t c = 0xFFFFu;
    c = lpr_crc16_update(c, cmd);
    for (int k = 0; k < 4; k++) c = lpr_crc16_update(c, (uint8_t)((len >> (8 * k)) & 0xFFu));
    uart_putc(0xAAu);
    uart_putc(0x55u);
    uart_putc(cmd);
    for (int k = 0; k < 4; k++) uart_putc((uint8_t)((len >> (8 * k)) & 0xFFu));
    *crc = c;
}

static void proto_stream_byte(uint8_t b, uint16_t *crc)
{
    uart_putc(b);
    *crc = lpr_crc16_update(*crc, b);
}

static void proto_stream_end(uint16_t crc)
{
    uart_putc((uint8_t)(crc & 0xFFu));
    uart_putc((uint8_t)((crc >> 8) & 0xFFu));
}

static void command_error(uint32_t code);
static void capture_release(void);

static void capture_snap_run(void)
{
    uint8_t  *resp = (uint8_t *)g_resp_dlm;
    uint32_t *rw   = g_resp_dlm;
    int8_t   *ping = (int8_t *)CNN_PING_RAM_BASE;
    int8_t   *pong = (int8_t *)CNN_PONG_RAM_BASE;
    const lpr_layer_desc_t *descs = (const lpr_layer_desc_t *)CNN_DESC_RAM_BASE;
    const uint32_t *weights       = (const uint32_t *)CNN_WEIGHT_RAM_BASE;
    const volatile uint16_t *frame = (const volatile uint16_t *)VID_HD_FRAME_BASE;

    g_capture_hold = 1u;
    reg_write(VID_REG_SNAPSHOT, 0u);
    uint32_t started = ae350_rdcycle();
    uint32_t status = reg_read(VID_REG_STATUS);
    uint32_t fc0 = (status >> 8) & 255u;
    /* Bound the entire wait, including when no HD frame has ever been
     * published. Never launch millions of nested 1024-poll handshakes. */
    while (((status >> 8) & 255u) == fc0 &&
           (uint32_t)(ae350_rdcycle() - started) < 100u * CPU_CYCLES_PER_MS)
        status = reg_read(VID_REG_STATUS);
    int pinned = (status & 0x18u) == 0x18u && acquire_hd_frame();
    g_snapshot_info = (snapshot_info_t){
        .version = 0x00020001u, .package_crc = g_package_crc,
        .cpu_khz = CPU_CYCLES_PER_MS, .cnn_khz = CNN_CYCLES_PER_MS
    };
    uint32_t timeouts_before = g_cnn_timeouts;

    lpr_det_t dets[LPR_MAX_DETS];
    int16_t hx0[LPR_MAX_DETS], hy0[LPR_MAX_DETS], hx1[LPR_MAX_DETS], hy1[LPR_MAX_DETS];
    int used_center = 0, n_det = 0;
    uint32_t pre_cyc = 0, det_cyc = 0, decode_cyc = 0;
    lpr_hd_reads = 0u;
    uint32_t t0 = ae350_rdcycle();
    if (pinned && g_weights_ready) {
        n_det = detect_native_hd(frame, ping, pong, descs, weights, 0, dets, hx0, hy0, hx1, hy1,
                                 &used_center, &pre_cyc, &det_cyc, &decode_cyc);
    }
    uint32_t t1 = ae350_rdcycle();
    g_snapshot_info.det_pre = pre_cyc;
    g_snapshot_info.det_cnn = det_cyc;
    g_snapshot_info.det_decode = decode_cyc;
    g_snapshot_info.det_reads = lpr_hd_reads;
    g_snapshot_info.passes = (lpr_hd_reads > 2u * 160u * 128u) ? 2u : !!lpr_hd_reads;
    if (n_det > 4) n_det = 4;

    uint32_t pos = 20u;
    uint32_t tensor_pos = 20u + 32u * (uint32_t)n_det;   /* tensor follows the det records */
    uint16_t first_crc = 0;
    int8_t preview[OCR_PIXELS];
    for (int i = 0; i < n_det; i++) {
        uint32_t crop_start = ae350_rdcycle();
        lpr_hd_crop_160x48_px(frame, hx0[i], hy0[i], hx1[i], hy1[i], ping);
        g_snapshot_info.crop += ae350_rdcycle() - crop_start;
        ocr_read_t read;
        g_snapshot_info.ocr_cnn += run_ocr(ping, pong, descs, weights, 0, 1,
                                           i == 0, preview, &read, &g_snapshot_info.ocr_decode);
        if (i == 0) {
            first_crc = read.crc;
            for (int p = 0; p < OCR_PIXELS; p++) resp[tensor_pos + (uint32_t)p] = (uint8_t)preview[p] ^ 0x80u;
        }
        const char *txt = read.text;
        int tl = read.len;
        uint16_t conf = read.conf;
        uint16_t *h = (uint16_t *)(resp + pos);
        h[0] = (uint16_t)hx0[i]; h[1] = (uint16_t)hy0[i];
        h[2] = (uint16_t)hx1[i]; h[3] = (uint16_t)hy1[i];
        h[4] = dets[i].score;    h[5] = conf;
        h[6] = (uint16_t)tl;     h[7] = (uint16_t)(used_center | (read.rotated << 1));
        for (int k = 0; k < 16; k++) resp[pos + 16u + (uint32_t)k] = (k <= tl) ? (uint8_t)txt[k] : 0u;
        pos += 32u;
    }
    uint32_t t2 = ae350_rdcycle();
    if (!pinned || !g_weights_ready || g_cnn_timeouts != timeouts_before) {
        capture_release();
        command_error(!pinned ? 0xEEEE0005u : (!g_weights_ready ? 0xEEEE0006u : 0xEEEE0004u));
        return;
    }
    if (n_det > 0) {
        pos += OCR_PIXELS;
        /* Backward-compatible trailer, little endian. Compare actual network
         * output bytes before the host greedy and firmware VN decoders diverge. */
        rw[pos / 4u] = 0x43520000u | first_crc;
        rw[pos / 4u + 1u] = g_package_crc;
        pos += 8u;
    }
    rw[0] = (uint32_t)n_det;
    rw[1] = pinned ? ((reg_read(VID_REG_SNAPSHOT) >> 8) & 0xFFu) : 0xFFFFFFFFu;
    rw[2] = cycles_to_ms(t1 - t0);
    rw[3] = cycles_to_ms(t2 - t1);
    rw[4] = lpr_hd_reads;
    proto_send(CMD_SNAP_RUN, resp, pos);
}

static void capture_snap_roi(const uint8_t *rx)
{
    const volatile uint16_t *frame = (const volatile uint16_t *)VID_HD_FRAME_BASE;
    int x0 = rx[0] | (rx[1] << 8), y0 = rx[2] | (rx[3] << 8);
    int w  = rx[4] | (rx[5] << 8), h  = rx[6] | (rx[7] << 8);
    int st = rx[8] | (rx[9] << 8);
    if (st < 1) st = 1;
    if (x0 > 1279) x0 = 1279;
    if (y0 > 719)  y0 = 719;
    if (x0 + w > 1280) w = 1280 - x0;
    if (y0 + h > 720)  h = 720 - y0;
    int ow = (w + st - 1) / st, oh = (h + st - 1) / st;
    int pinned = (reg_read(VID_REG_SNAPSHOT) & 1u) != 0u;
    uint16_t crc;
    proto_stream_begin(CMD_SNAP_ROI, (uint32_t)(ow * oh), &crc);
    for (int yy = 0; yy < oh; yy++) {
        for (int xx = 0; xx < ow; xx++) {
            uint8_t g = pinned ? lpr_hd_gray_at(frame, x0 + xx * st, y0 + yy * st) : 0u;
            proto_stream_byte(g, &crc);
        }
    }
    proto_stream_end(crc);
}

static void capture_release(void)
{
    reg_write(VID_REG_SNAPSHOT, 0u);
    g_capture_hold = 0u;
    g_last_hd_seq  = 256u;
    g_prev_inf_valid = 0u;
    tracker_reset();
}

static int valid_request(uint8_t cmd, uint32_t len, const uint32_t *words)
{
    switch (cmd) {
    case CMD_RUN_LPR:
    case CMD_RUN_LPR_CPU:
        return len == 320u * 240u;
    case CMD_SNAP_INFO:
        return !len && g_capture_hold;
    case CMD_SNAP_ROI:
        return len == 10 && g_capture_hold && (reg_read(VID_REG_SNAPSHOT) & 1u);
    case CMD_LOAD_DESC:
    case CMD_LOAD_WEIGHTS: {
        uint32_t cap = cmd == CMD_LOAD_DESC ? 256u : 65536u;
        return len >= 8u && !(len & 3u) && words[0] < cap && (len - 4u) / 4u <= cap - words[0];
    }
    case CMD_RUN_CNN_RAW:
        return len >= 16u && len <= 65552u && words[0] < 32u &&
               words[1] && words[1] <= 32u - words[0] && words[2] <= 1u && words[3] <= 65536u;
    case CMD_CRC_MEM:
        return 1;
    default:
        return !len;
    }
}

static void command_error(uint32_t code)
{
    g_resp_dlm[0] = code;
    proto_send(0xFFu, (uint8_t *)g_resp_dlm, 4u);
}

static void handle_command(uint8_t cmd, uint32_t len, uint8_t *rx)
{
    uint32_t *rxw = (uint32_t *)rx;
    uint8_t *resp = (uint8_t *)g_resp_dlm;
    uint32_t *rw  = g_resp_dlm;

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
            g_package_crc = 0u;  /* Host has modified the flash-loaded model. */
            uint32_t off = rxw[0];
            uint32_t nw = (len - 4u) >> 2;
            volatile uint32_t *dst = (volatile uint32_t *)CNN_DESC_RAM_BASE + off;
            for (uint32_t i = 0; i < nw; i++) dst[i] = rxw[1u + i];
            rw[0] = nw;
            proto_send(CMD_LOAD_DESC, resp, 4u);
            break;
        }

        case CMD_LOAD_WEIGHTS: {
            g_package_crc = 0u;  /* Host has modified the flash-loaded model. */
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
            if (4u + out_nb > sizeof(g_resp_dlm)) resp = (uint8_t *)DDR_RESP_BUF_ADDR;
            volatile uint8_t *ping = (volatile uint8_t *)CNN_PING_RAM_BASE;
            for (uint32_t i = 0; i < in_nb; i++) ping[i] = rx[16u + i];
            ((uint32_t *)resp)[0] = cnn_fpga_run(d_base, n_lay);
            if (!((uint32_t *)resp)[0]) { command_error(0xEEEE0004u); break; }
            volatile uint8_t *src_out = (volatile uint8_t *)(uintptr_t)(out_bk ? CNN_PONG_RAM_BASE : CNN_PING_RAM_BASE);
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

        case CMD_SNAP_RUN:
            capture_snap_run();
            break;

        case CMD_SNAP_ROI:
            capture_snap_roi(rx);
            break;

        case CMD_SNAP_INFO:
            proto_send(cmd, (const uint8_t *)&g_snapshot_info, sizeof(g_snapshot_info));
            break;

        case CMD_SNAP_RELEASE:
            capture_release();
            rw[0] = 0u;
            proto_send(CMD_SNAP_RELEASE, resp, 4u);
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
    uart_puts("[LPR-AE350] Live HD v2.1. Ready (115200 8N1). s=status, p=preview, 0..2=sharp, v=vote, b=hd/bsram, t=tpg.\r\n");

    for (;;) {
        if ((reg_read(UART_LSR) & UART_LSR_DR) != 0u) {
            uint8_t b0 = (uint8_t)(reg_read(UART_RBR_THR) & 0xFFu);
            if (b0 == 's' || b0 == 'S' || b0 == '?') {
                uart_log_status();
                continue;
            }
            if (b0 == 'x' || b0 == 'X') {
                capture_release();
                uart_puts("[LPR-AE350] Capture hold released, live mode resumed.\r\n");
                continue;
            }
            if (b0 == 'p' || b0 == 'P') {
                g_dump_crop_once = 1u;
                uart_puts("[LPR-AE350] Armed 160x48 OCR crop ASCII preview for next plate...\r\n");
                continue;
            }
            if (b0 == 'b' || b0 == 'B') {
                g_force_bsram ^= 1u;
                g_last_hd_seq = 256u;
                tracker_reset();
                reg_write(VID_REG_SNAPSHOT, 0u);
                reg_write(VID_REG_CTRL, g_force_bsram ? 0x24u : 0x04u);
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
            uint8_t header[6], trailer[2];
            if (!uart_receive(header, sizeof(header)) || header[0] != 0x55u) continue;
            uint8_t cmd = header[1];
            uint32_t len = header[2] | ((uint32_t)header[3] << 8) |
                           ((uint32_t)header[4] << 16) | ((uint32_t)header[5] << 24);
            if (len > 262148u) {
                command_error(0xEEEE0003u);
                continue;
            }
            /* The largest upload can exceed the image scratch area. */
            uint8_t *rx = len <= sizeof(g_rx_small) ? g_rx_small :
                (uint8_t *)(uintptr_t)(len > 0x20000u ? DDR_TEST_256K_ADDR : DDR_IMG_320x240_ADDR);
            if (!uart_receive(rx, len) || !uart_receive(trailer, 2u)) continue;
            uint16_t crc = lpr_crc16(header + 1, 5u);
            for (uint32_t i = 0; i < len; ++i) crc = lpr_crc16_update(crc, rx[i]);
            uint16_t rx_crc = trailer[0] | ((uint16_t)trailer[1] << 8);
            if (rx_crc != crc) {
                command_error(0xEEEE0001u);
            } else if (!valid_request(cmd, len, (const uint32_t *)rx)) {
                command_error(0xEEEE0003u);
            } else {
                handle_command(cmd, len, rx);
                g_capture_cyc = ae350_rdcycle();
            }
            continue;
        }

        if (g_capture_hold) {
            /* PC capture tool vanished mid-session: resume live mode after ~5 s of silence */
            uint32_t lim = CPU_CYCLES_PER_MS * 5000u;
            if ((uint32_t)(ae350_rdcycle() - g_capture_cyc) > lim) {
                capture_release();
                uart_puts("[LPR-AE350] Capture timeout, live mode resumed.\r\n");
            }
        }

        if (g_weights_ready != 0u && !g_capture_hold) {
            uint32_t vst = reg_read(VID_REG_STATUS);
            if (!(vst & 0x08u) && g_trk.active) {
                tracker_reset();
                g_prev_inf_valid = 0u;
                reg_write(VID_REG_OSD_NBOX, 0u);
            }
            if (((vst >> 16) == 0xCA56u) && ((vst & 0x08u) != 0u)) {
                uint32_t fc = (vst >> 8) & 0xFFu;
                if (fc != g_last_frame_cnt) {
                    g_last_frame_cnt = fc;
                    uint32_t base_ctrl = (reg_read(VID_REG_CTRL) & 0x08u) | (g_force_bsram ? 0x24u : 0x04u);
                    reg_write(VID_REG_CTRL, base_ctrl);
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
                        reg_write(VID_REG_CTRL, base_ctrl | 0x01u);
                        volatile uint8_t *vfb = (volatile uint8_t *)VID_FB_BASE;
                        uint8_t *dst = (uint8_t *)DDR_IMG_320x240_ADDR;
                        for (uint32_t i = 0; i < 76800u; i++) dst[i] = vfb[i];
                        reg_write(VID_REG_CTRL, base_ctrl);
                    }
                    run_lpr_pipeline(0, CMD_RUN_LPR, 0, fc, hd);
                }
            }
        }
    }
}
