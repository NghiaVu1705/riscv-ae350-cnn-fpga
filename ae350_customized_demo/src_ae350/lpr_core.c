/* Portable pure-integer LPR ops + bit-exact INT8 CPU CNN baseline */
#include "lpr_core.h"
#include "lpr_luts.h"

uint16_t lpr_crc16_update(uint16_t crc, uint8_t b)
{
    crc ^= (uint16_t)b << 8;
    for (int k = 0; k < 8; k++) {
        crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u) : (uint16_t)(crc << 1);
    }
    return crc;
}

uint16_t lpr_crc16(const uint8_t *data, uint32_t len)
{
    uint16_t crc = 0xFFFFu;
    for (uint32_t i = 0; i < len; i++) {
        crc = lpr_crc16_update(crc, data[i]);
    }
    return crc;
}

void lpr_rgb565_to_gray(const uint16_t *src, uint8_t *dst, int w, int h)
{
    int n = w * h;
    for (int i = 0; i < n; i++) {
        uint16_t p = src[i];
        uint32_t r = ((p >> 11) & 0x1Fu) << 3;
        uint32_t g = ((p >> 5)  & 0x3Fu) << 2;
        uint32_t b = ( p        & 0x1Fu) << 3;
        /* BT.601 integer luminance: (77*R + 150*G + 29*B) >> 8 */
        dst[i] = (uint8_t)((77u * r + 150u * g + 29u * b) >> 8);
    }
}

/* Expand full-range RGB565 and use the same luma weights as the video RTL. */
static uint8_t hd_gray565(uint16_t p)
{
    unsigned r = p >> 11, g = (p >> 5) & 63u, b = p & 31u;
    r = (r << 3) | (r >> 2);
    g = (g << 2) | (g >> 4);
    b = (b << 3) | (b >> 2);
    return (uint8_t)((r + 2u*g + b) >> 2);
}

void lpr_hd_detector_input(const volatile uint16_t *rgb565, int8_t *dst, int center)
{
    int pitch = center ? 4 : 8;
    if (center) rgb565 += 180 * 1280 + 320;
    for (int y = 0; y < 128; ++y) {
        int sy = 3 * ((y * 240) / 128);
        const volatile uint16_t *row = rgb565 + 1280 * (center ? sy / 2 : sy);
        for (int x = 0; x < 160; ++x) {
            unsigned a = hd_gray565(row[pitch*x]);
            unsigned b = hd_gray565(row[pitch*x + pitch/2]);
            *dst++ = (int8_t)(((a + b) >> 1) ^ 0x80u);
        }
    }
}

void lpr_hd_map_center_dets(lpr_det_t *dets, int n_det)
{
    /* Inputs are clamped to 320x240 by the decoder. The global box then
       lies within the central 160x120 rectangle on the shared OSD grid. */
    for (int i = 0; i < n_det; i++) {
        dets[i].x0 = 80 + dets[i].x0 / 2;
        dets[i].y0 = 60 + dets[i].y0 / 2;
        dets[i].x1 = 80 + (dets[i].x1 + 1) / 2;
        dets[i].y1 = 60 + (dets[i].y1 + 1) / 2;
    }
}

void lpr_hd_crop_160x48(const volatile uint16_t *rgb565, int x0, int y0,
                        int x1, int y1, int8_t *dst)
{
    /* Detector boxes are clamped on the 320x240 grid. */
    int width = 4 * (x1 - x0), height = 3 * (y1 - y0);
    for (int y = 0; y < 48; ++y) {
        int sy = 3*y0 + (y * height) / 48;
        const volatile uint16_t *row = rgb565 + 1280 * sy + 4*x0;
        for (int x = 0; x < 160; ++x) {
            uint8_t gray = hd_gray565(row[(x * width) / 160]);
            *dst++ = (int8_t)(gray ^ 0x80u);
        }
    }
}

void lpr_resize_320x240_to_160x128_int8(const uint8_t *src, int8_t *dst)
{
    for (int dy = 0; dy < 128; dy++) {
        int sy = (dy * 240) / 128;
        const uint8_t *row_s = src + sy * 320;
        int8_t *row_d = dst + dy * 160;
        for (int dx = 0; dx < 160; dx++) {
            uint32_t avg = ((uint32_t)row_s[dx << 1] + (uint32_t)row_s[(dx << 1) + 1]) >> 1;
            row_d[dx] = (int8_t)(avg ^ 0x80u);
        }
    }
}

void lpr_crop_resize_160x48_int8(const uint8_t *src_320x240,
                                 int x0, int y0, int x1, int y1,
                                 int8_t *dst)
{
    int cw = x1 - x0;
    int ch = y1 - y0;
    if (cw < 4) cw = 4;
    if (ch < 4) ch = 4;
    for (int dy = 0; dy < 48; dy++) {
        int sy = y0 + (dy * ch) / 48;
        if (sy < 0) sy = 0;
        if (sy > 239) sy = 239;
        const uint8_t *row_s = src_320x240 + sy * 320;
        int8_t *row_d = dst + dy * 160;
        for (int dx = 0; dx < 160; dx++) {
            int sx = x0 + (dx * cw) / 160;
            if (sx < 0) sx = 0;
            if (sx > 319) sx = 319;
            row_d[dx] = (int8_t)(row_s[sx] ^ 0x80u);
        }
    }
}

static int box_iou_pct(const lpr_det_t *a, const lpr_det_t *b)
{
    int ix0 = (a->x0 > b->x0) ? a->x0 : b->x0;
    int iy0 = (a->y0 > b->y0) ? a->y0 : b->y0;
    int ix1 = (a->x1 < b->x1) ? a->x1 : b->x1;
    int iy1 = (a->y1 < b->y1) ? a->y1 : b->y1;
    if (ix1 <= ix0 || iy1 <= iy0) return 0;
    int inter = (ix1 - ix0) * (iy1 - iy0);
    int area_a = (a->x1 - a->x0) * (a->y1 - a->y0);
    int area_b = (b->x1 - b->x0) * (b->y1 - b->y0);
    int uni = area_a + area_b - inter;
    return (uni > 0) ? (inter * 100) / uni : 0;
}

int lpr_decode_plate_nms(const int8_t *logits_5x8x10, lpr_det_t *out_dets, int max_dets)
{
    lpr_det_t cand[16];
    uint8_t alive[16];
    int n_cand = 0;

    for (int gy = 0; gy < 8; gy++) {
        for (int gx = 0; gx < 10; gx++) {
            int cell = gy * 10 + gx;
            int8_t q0 = logits_5x8x10[cell];
            if (q0 >= LPR_DET_LOGIT_THR && n_cand < 16) {
                int8_t q1 = logits_5x8x10[80  + cell];
                int8_t q2 = logits_5x8x10[160 + cell];
                int8_t q3 = logits_5x8x10[240 + cell];
                int8_t q4 = logits_5x8x10[320 + cell];

                int score = LPR_SIG_LUT[q0 + 128];
                int sx    = LPR_SIG_LUT[q1 + 128];
                int sy    = LPR_SIG_LUT[q2 + 128];
                int bw    = LPR_EXW_LUT[q3 + 128];
                int bh    = LPR_EXH_LUT[q4 + 128];

                int cx160 = (gx << 4) + ((sx * 16) >> 8);
                int cy128 = (gy << 4) + ((sy * 16) >> 8);
                int x0 = (cx160 - (bw >> 1)) << 1;
                int x1 = (cx160 + (bw >> 1)) << 1;
                int y0 = ((cy128 - (bh >> 1)) * 240) >> 7;
                int y1 = ((cy128 + (bh >> 1)) * 240) >> 7;

                /* +5% safety margin on all 4 borders */
                int px = (x1 - x0) / 20;
                int py = (y1 - y0) / 20;
                x0 -= px; x1 += px;
                y0 -= py; y1 += py;
                if (x0 < 0) x0 = 0;
                if (y0 < 0) y0 = 0;
                if (x1 > 319) x1 = 319;
                if (y1 > 239) y1 = 239;

                cand[n_cand].x0 = (int16_t)x0;
                cand[n_cand].y0 = (int16_t)y0;
                cand[n_cand].x1 = (int16_t)x1;
                cand[n_cand].y1 = (int16_t)y1;
                cand[n_cand].score = (uint16_t)score;
                cand[n_cand].text_len = 0;
                cand[n_cand].text[0] = '\0';
                alive[n_cand] = 1;
                n_cand++;
            }
        }
    }

    /* Sort descending by score */
    for (int i = 0; i < n_cand; i++) {
        int best = i;
        for (int j = i + 1; j < n_cand; j++) {
            if (cand[j].score > cand[best].score) best = j;
        }
        if (best != i) {
            lpr_det_t tmp = cand[i];
            cand[i] = cand[best];
            cand[best] = tmp;
        }
    }

    /* Greedy NMS @ IoU >= 45% */
    int n_keep = 0;
    for (int i = 0; i < n_cand && n_keep < max_dets; i++) {
        if (!alive[i]) continue;
        out_dets[n_keep++] = cand[i];
        for (int j = i + 1; j < n_cand; j++) {
            if (alive[j] && box_iou_pct(&cand[i], &cand[j]) >= 45) {
                alive[j] = 0;
            }
        }
    }
    return n_keep;
}

int lpr_ctc_greedy_decode(const int8_t *logits_64x2x30, char *out_str, int max_len)
{
    int prev = -1;
    int len = 0;
    for (int half = 0; half < 2; half++) {
        int ch_off  = (half == 0) ? 0  : 32;
        int row_off = (half == 0) ? 0  : 30;
        for (int t = 0; t < 30; t++) {
            int best_c = 0;
            int best_v = -129;
            for (int c = 0; c < 32; c++) {
                int v = logits_64x2x30[(ch_off + c) * 60 + row_off + t];
                if (v > best_v) {
                    best_v = v;
                    best_c = c;
                }
            }
            if (best_c != prev && best_c != LPR_CTC_BLANK && best_c < LPR_ALPHABET_LEN) {
                if (len < max_len - 1) {
                    out_str[len++] = LPR_ALPHABET[best_c];
                }
            }
            prev = best_c;
        }
    }
    out_str[len] = '\0';
    return len;
}

/* -----------------------------------------------------------------------------
 * Bit-Exact INT8 CPU CNN Reference Runner (matches lpr_cnn_core.v 100%)
 * -------------------------------------------------------------------------- */
static inline int8_t requant_int8(int32_t acc, uint16_t mult, uint8_t shift, int relu)
{
    int64_t prod = (int64_t)acc * (int64_t)mult;
    int64_t rnd  = (shift > 0) ? ((int64_t)1 << (shift - 1)) : 0;
    int64_t rq   = (prod + rnd) >> shift; /* two's-complement arithmetic right shift */
    int64_t lo   = relu ? 0 : -128;
    if (rq < lo)  rq = lo;
    if (rq > 127) rq = 127;
    return (int8_t)rq;
}

void lpr_cnn_run_layer_cpu(const lpr_layer_desc_t *desc,
                           const uint32_t *weight_bsram,
                           const int8_t *in_buf,
                           int8_t *out_buf)
{
    uint32_t flags      =  desc->w[1] & 0xFFu;
    uint32_t w_word_off = (desc->w[1] >> 8) & 0xFFFFFFu;
    int      h_in       = (int)(desc->w[2] & 0xFFFu);
    int      w_in       = (int)((desc->w[2] >> 12) & 0xFFFu);
    int      c_in       = (int)(desc->w[3] & 0x3FFu);
    int      c_out      = (int)((desc->w[3] >> 10) & 0x3FFu);
    uint32_t q_word_off =  desc->w[4];

    int relu     = (flags & 1u) != 0;
    int pool2    = (flags & 2u) != 0;
    int pad_same = (flags & 4u) != 0;

    int h_conv = pad_same ? h_in : (h_in - 2);
    int w_conv = pad_same ? w_in : (w_in - 2);
    int h_out  = pool2 ? (h_conv >> 1) : h_conv;
    int w_out  = pool2 ? (w_conv >> 1) : w_conv;
    int pad    = pad_same ? 1 : 0;

    const int8_t *w_base = (const int8_t *)(weight_bsram + w_word_off);
    const uint32_t *q_base = weight_bsram + q_word_off;

    int8_t row_pool[160];

    for (int oc = 0; oc < c_out; oc++) {
        int tile = oc >> 4;
        int p    = oc & 15;

        int32_t  bias  = (int32_t)q_base[oc * 2];
        uint32_t ms    = q_base[oc * 2 + 1];
        uint16_t mult  = (uint16_t)(ms & 0xFFFFu);
        uint8_t  shift = (uint8_t)((ms >> 16) & 0x1Fu);

        int8_t *out_ch = out_buf + oc * (h_out * w_out);

        for (int y = 0; y < h_conv; y++) {
            int8_t hprev = -128;
            for (int x = 0; x < w_conv; x++) {
                int32_t acc = bias;
                for (int ic = 0; ic < c_in; ic++) {
                    const int8_t *wk = w_base + ((tile * c_in + ic) * 144) + p * 9;
                    const int8_t *in_ch = in_buf + ic * (h_in * w_in);
                    for (int ky = 0; ky < 3; ky++) {
                        int ry = y + ky - pad;
                        if (ry < 0 || ry >= h_in) continue;
                        const int8_t *in_row = in_ch + ry * w_in;
                        for (int kx = 0; kx < 3; kx++) {
                            int rx = x + kx - pad;
                            if (rx < 0 || rx >= w_in) continue;
                            acc += (int32_t)in_row[rx] * (int32_t)wk[ky * 3 + kx];
                        }
                    }
                }
                int8_t yq = requant_int8(acc, mult, shift, relu);
                if (!pool2) {
                    out_ch[y * w_out + x] = yq;
                } else {
                    if ((x & 1) == 0) {
                        hprev = yq;
                    } else {
                        int8_t hm = (yq > hprev) ? yq : hprev;
                        int xo = x >> 1;
                        if ((y & 1) == 0) {
                            row_pool[xo] = hm;
                        } else {
                            int8_t vm = (hm > row_pool[xo]) ? hm : row_pool[xo];
                            out_ch[(y >> 1) * w_out + xo] = vm;
                        }
                    }
                }
            }
        }
    }
}

void lpr_cnn_run_model_cpu(const lpr_layer_desc_t *desc_table,
                           const uint32_t *weight_bsram,
                           int desc_base,
                           int n_layer,
                           int8_t *ping_buf,
                           int8_t *pong_buf)
{
    for (int i = 0; i < n_layer; i++) {
        const lpr_layer_desc_t *d = &desc_table[desc_base + i];
        int in_bank  = (int)(d->w[0] & 1u);
        int out_bank = (int)((d->w[0] >> 16) & 1u);
        const int8_t *src = in_bank  ? pong_buf : ping_buf;
        int8_t       *dst = out_bank ? pong_buf : ping_buf;
        lpr_cnn_run_layer_cpu(d, weight_bsram, src, dst);
    }
}
