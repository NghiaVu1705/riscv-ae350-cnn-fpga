/* Portable pure-integer LPR ops + bit-exact INT8 CPU CNN baseline */
#include "lpr_core.h"
#include "lpr_luts.h"

/* Every grid cell above threshold is a candidate (10x8 grid), sorted by score before NMS,
 * exactly like the MacBook decoder (was: first 16 cells in raster order). */
#define LPR_MAX_CAND 80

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

/* Exact full-range RGB565 -> BT.601 Gray8 (matches OpenCV BGR2GRAY on MacBook) */
static inline uint8_t bt601_gray565(uint16_t p)
{
    uint32_t r5 = (p >> 11) & 31u;
    uint32_t g6 = (p >> 5)  & 63u;
    uint32_t b5 =  p        & 31u;
    uint32_t r8 = (r5 << 3) | (r5 >> 2);
    uint32_t g8 = (g6 << 2) | (g6 >> 4);
    uint32_t b8 = (b5 << 3) | (b5 >> 2);
    return (uint8_t)((77u * r8 + 150u * g8 + 29u * b8 + 128u) >> 8);
}

void lpr_rgb565_to_gray(const uint16_t *src, uint8_t *dst, int w, int h)
{
    int n = w * h;
    for (int i = 0; i < n; i++) {
        dst[i] = bt601_gray565(src[i]);
    }
}

/* Count RGB565 pixels, independently of the number of AHB transactions. */
uint32_t lpr_hd_reads = 0u;

uint8_t lpr_hd_gray_at(const volatile uint16_t *rgb565, int x, int y)
{
    return bt601_gray565(rgb565[1280 * y + x]);
}

static void fetch_hd_gray_span(const volatile uint16_t *row_base, int x0, int w, uint8_t *out_g)
{
    const volatile uint16_t *p = row_base + x0;
    lpr_hd_reads += (uint32_t)w;
    /* The pinned frame is immutable, 2560-byte pitch, little endian.
     * Peel an unaligned edge and fetch adjacent pixels in one AHB transfer. */
    typedef uint32_t rgb_pair_t __attribute__((__may_alias__));
    int i = 0;
    if (((uintptr_t)p & 2u) && w) {
        out_g[0] = bt601_gray565(p[0]);
        i = 1;
    }
    for (; i + 1 < w; i += 2) {
        uint32_t pair = *(const volatile rgb_pair_t *)(p + i);
        out_g[i] = bt601_gray565((uint16_t)pair);
        out_g[i + 1] = bt601_gray565((uint16_t)(pair >> 16));
    }
    if (i < w) out_g[i] = bt601_gray565(p[i]);
}

void lpr_hd_detector_input(const volatile uint16_t *rgb565, int8_t *dst, int center)
{
    lpr_hd_reads += center ? (160u * 128u * 2u) : (160u * 128u * 4u);
    if (center) {
        const volatile uint16_t *base = rgb565 + 180 * 1280 + 320;
        for (int y = 0; y < 128; ++y) {
            int sy = 3 * ((y * 240) / 128);
            const volatile uint16_t *row = base + 1280 * (sy / 2);
            for (int x = 0; x < 160; ++x) {
                unsigned a = bt601_gray565(row[4 * x]);
                unsigned b = bt601_gray565(row[4 * x + 2]);
                *dst++ = (int8_t)(((a + b) >> 1) ^ 0x80u);
            }
        }
        return;
    }

    /* Full 1280x720 wide view: 4-point 2D N-Rooks anti-aliased sampling (pure 16-bit lhu)
     * Touches 4 distinct rows (+0,+1,+3,+4) and 4 distinct cols (+1,+5,+3,+7) per 8x5.6 cell
     * so close-up & 2-line plate borders never drop between skipped scanlines! */
    for (int y = 0; y < 128; ++y) {
        int sy0 = (y * 720) / 128;
        int sy1 = (sy0 + 1 < 720) ? (sy0 + 1) : 719;
        int sy3 = (sy0 + 3 < 720) ? (sy0 + 3) : 719;
        int sy4 = (sy0 + 4 < 720) ? (sy0 + 4) : 719;
        const volatile uint16_t *r0 = rgb565 + 1280 * sy0;
        const volatile uint16_t *r1 = rgb565 + 1280 * sy1;
        const volatile uint16_t *r3 = rgb565 + 1280 * sy3;
        const volatile uint16_t *r4 = rgb565 + 1280 * sy4;
        for (int x = 0; x < 160; ++x) {
            int sx = x * 8;
            uint32_t g = (uint32_t)bt601_gray565(r0[sx + 1])
                       + (uint32_t)bt601_gray565(r1[sx + 5])
                       + (uint32_t)bt601_gray565(r3[sx + 3])
                       + (uint32_t)bt601_gray565(r4[sx + 7]);
            *dst++ = (int8_t)(((g + 2u) >> 2) ^ 0x80u);
        }
    }
}

void lpr_hd_map_center_dets(lpr_det_t *dets, int n_det)
{
    for (int i = 0; i < n_det; i++) {
        dets[i].x0 = (int16_t)(80 + dets[i].x0 / 2);
        dets[i].y0 = (int16_t)(60 + dets[i].y0 / 2);
        dets[i].x1 = (int16_t)(80 + (dets[i].x1 + 1) / 2);
        dets[i].y1 = (int16_t)(60 + (dets[i].y1 + 1) / 2);
    }
}

/* Separable 1-pass hybrid INTER_AREA (w>=160, h>=48) / INTER_LINEAR (w<160, h<48) resizer:
 *   - Matches MacBook Software/Demo/lpr_engine.py (cv2.INTER_AREA if w>=160 else cv2.INTER_LINEAR)
 *   - Streams each DDR3 source row AT MOST ONCE via pure 16-bit halfword reads
 *   - Conservative glare/shadow rescue ONLY when crop loses mid-gray 128 zero-crossing */
static void project_row_160(const uint8_t *rg, int w, uint32_t h_proj[160], uint16_t h_wsum[160])
{
    if (w < 160) {
        for (int dx = 0; dx < 160; ++dx) {
            int fx_q8 = (((2 * dx + 1) * w) << 7) / 160 - 128;
            if (fx_q8 <= 0) {
                h_proj[dx] = (uint32_t)rg[0] << 8;
            } else if (fx_q8 >= ((w - 1) << 8)) {
                h_proj[dx] = (uint32_t)rg[w - 1] << 8;
            } else {
                int sx = fx_q8 >> 8;
                int a  = fx_q8 & 255;
                h_proj[dx] = (uint32_t)rg[sx] * (uint32_t)(256 - a)
                           + (uint32_t)rg[sx + 1] * (uint32_t)a;
            }
            h_wsum[dx] = 256u;
        }
        return;
    }

    for (int dx = 0; dx < 160; ++dx) {
        int xa_q4 = (dx * w * 16) / 160;
        int xb_q4 = ((dx + 1) * w * 16) / 160;
        if (xb_q4 <= xa_q4) xb_q4 = xa_q4 + 16;
        int sx0 = xa_q4 >> 4;
        int sx1 = (xb_q4 - 1) >> 4;
        if (sx0 >= w) sx0 = w - 1;
        if (sx1 >= w) sx1 = w - 1;

        uint32_t acc = 0;
        uint16_t ws  = 0;
        for (int sx = sx0; sx <= sx1; ++sx) {
            int lo = (sx << 4) < xa_q4 ? xa_q4 : (sx << 4);
            int hi = ((sx + 1) << 4) > xb_q4 ? xb_q4 : ((sx + 1) << 4);
            int wx = hi - lo;
            acc += (uint32_t)rg[sx] * (uint32_t)wx;
            ws  = (uint16_t)(ws + (uint16_t)wx);
        }
        h_proj[dx] = acc;
        h_wsum[dx] = ws;
    }
}

static void rescue_extreme_exposure_160x48(uint8_t gbuf[48 * 160], int8_t *dst)
{
    uint16_t hist[64];
    for (int b = 0; b < 64; ++b) hist[b] = 0u;
    int roi_n = 0;
    for (int y = 8; y < 40; ++y) {
        const uint8_t *r = gbuf + y * 160;
        for (int x = 12; x < 148; ++x) {
            hist[r[x] >> 2]++;
            roi_n++;
        }
    }
    int thr_lo = (roi_n * 6) / 100;   /* p6  (dark character ink) */
    int thr_hi = (roi_n * 90) / 100;  /* p90 (bright plate background) */
    int acc = 0, b_lo = 0, b_hi = 63;
    for (int b = 0; b < 64; ++b) {
        acc += hist[b];
        if (acc >= thr_lo) { b_lo = b; break; }
    }
    acc = 0;
    for (int b = 0; b < 64; ++b) {
        acc += hist[b];
        if (acc >= thr_hi) { b_hi = b; break; }
    }
    int p_lo = (b_lo << 2) + 2;
    int p_hi = (b_hi << 2) + 2;
    int span = p_hi - p_lo;

    /* Leave normal exposures 100% untouched (bit-exact with MacBook OpenCV);
     * ONLY stretch when phone glare (p_lo >= 126) or deep shadow (p_hi <= 128)
     * shifts the plate's [p6, p90] range onto one side of INT8 zero (128). */
    if (span >= 18 && (p_lo >= 126 || p_hi <= 128)) {
        for (int i = 0; i < 48 * 160; ++i) {
            int v = 32 + ((int)gbuf[i] - p_lo) * 196 / span;
            if (v < 0)   v = 0;
            if (v > 255) v = 255;
            dst[i] = (int8_t)((uint8_t)v ^ 0x80u);
        }
    } else {
        for (int i = 0; i < 48 * 160; ++i) {
            dst[i] = (int8_t)(gbuf[i] ^ 0x80u);
        }
    }
}

void lpr_hd_crop_160x48_px(const volatile uint16_t *rgb565, int hx0, int hy0,
                           int hx1, int hy1, int8_t *dst)
{
    if (hx0 < 0) hx0 = 0;
    if (hy0 < 0) hy0 = 0;
    if (hx1 > 1280) hx1 = 1280;
    if (hy1 > 720)  hy1 = 720;
    int w = hx1 - hx0;
    int h = hy1 - hy0;
    if (w < 4) { w = 4; if (hx0 + w > 1280) hx0 = 1280 - w; }
    if (h < 4) { h = 4; if (hy0 + h > 720)  hy0 = 720 - h; }

    uint8_t  row_g[1280];
    uint8_t  gbuf[48 * 160];
    uint16_t h_wsum[160];

    if (h < 48) {
        uint32_t proj0[160], proj1[160];
        int yy0_c = -1, yy1_c = -1;
        for (int dy = 0; dy < 48; ++dy) {
            int fy_q8 = (((2 * dy + 1) * h) << 7) / 48 - 128;
            int sy0, sy1, ay;
            if (fy_q8 <= 0) {
                sy0 = 0; sy1 = 0; ay = 0;
            } else if (fy_q8 >= ((h - 1) << 8)) {
                sy0 = h - 1; sy1 = h - 1; ay = 0;
            } else {
                sy0 = fy_q8 >> 8;
                sy1 = sy0 + 1;
                ay  = fy_q8 & 255;
            }
            int yy0 = hy0 + sy0;
            int yy1 = hy0 + sy1;
            if (yy0 >= 720) yy0 = 719;
            if (yy1 >= 720) yy1 = 719;

            if (yy0 != yy0_c) {
                if (yy0 == yy1_c) {
                    for (int dx = 0; dx < 160; ++dx) proj0[dx] = proj1[dx];
                } else {
                    fetch_hd_gray_span(rgb565 + 1280 * yy0, hx0, w, row_g);
                    project_row_160(row_g, w, proj0, h_wsum);
                }
                yy0_c = yy0;
            }
            if (yy1 != yy0_c && yy1 != yy1_c) {
                fetch_hd_gray_span(rgb565 + 1280 * yy1, hx0, w, row_g);
                project_row_160(row_g, w, proj1, h_wsum);
                yy1_c = yy1;
            }

            uint8_t *grow = gbuf + dy * 160;
            const uint32_t *p1 = (yy1 == yy0_c) ? proj0 : proj1;
            for (int dx = 0; dx < 160; ++dx) {
                uint32_t v = proj0[dx] * (uint32_t)(256 - ay) + p1[dx] * (uint32_t)ay;
                uint32_t denom = (uint32_t)h_wsum[dx] << 8;
                grow[dx] = (uint8_t)((v + (denom >> 1)) / denom);
            }
        }
        rescue_extreme_exposure_160x48(gbuf, dst);
        return;
    }

    uint32_t cached_proj[160];
    int      cached_yy = -1;

    for (int dy = 0; dy < 48; ++dy) {
        int ya_q4 = (dy * h * 16) / 48;
        int yb_q4 = ((dy + 1) * h * 16) / 48;
        if (yb_q4 <= ya_q4) yb_q4 = ya_q4 + 16;
        int sy0 = ya_q4 >> 4;
        int sy1 = (yb_q4 - 1) >> 4;
        if (sy0 >= h) sy0 = h - 1;
        if (sy1 >= h) sy1 = h - 1;

        uint32_t v_acc[160];
        for (int dx = 0; dx < 160; ++dx) v_acc[dx] = 0;
        uint32_t wy_sum = 0;

        for (int sy = sy0; sy <= sy1; ++sy) {
            int lo = (sy << 4) < ya_q4 ? ya_q4 : (sy << 4);
            int hi = ((sy + 1) << 4) > yb_q4 ? yb_q4 : ((sy + 1) << 4);
            int wy = hi - lo;
            int yy = hy0 + sy;
            if (yy >= 720) yy = 719;
            if (yy != cached_yy) {
                fetch_hd_gray_span(rgb565 + 1280 * yy, hx0, w, row_g);
                project_row_160(row_g, w, cached_proj, h_wsum);
                cached_yy = yy;
            }
            for (int dx = 0; dx < 160; ++dx) {
                v_acc[dx] += cached_proj[dx] * (uint32_t)wy;
            }
            wy_sum += (uint32_t)wy;
        }

        uint8_t *grow = gbuf + dy * 160;
        for (int dx = 0; dx < 160; ++dx) {
            uint32_t denom = (uint32_t)h_wsum[dx] * wy_sum;
            grow[dx] = (uint8_t)((v_acc[dx] + (denom >> 1)) / denom);
        }
    }
    rescue_extreme_exposure_160x48(gbuf, dst);
}

void lpr_hd_crop_160x48(const volatile uint16_t *rgb565, int x0, int y0,
                        int x1, int y1, int8_t *dst)
{
    lpr_hd_crop_160x48_px(rgb565, 4 * x0, 3 * y0, 4 * x1, 3 * y1, dst);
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
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > 320) x1 = 320;
    if (y1 > 240) y1 = 240;
    int cw = x1 - x0;
    int ch = y1 - y0;
    if (cw < 4) { cw = 4; if (x0 > 316) x0 = 316; }
    if (ch < 4) { ch = 4; if (y0 > 236) y0 = 236; }

    uint32_t cached_proj[160];
    uint16_t h_wsum[160];
    int      cached_yy = -1;

    for (int dy = 0; dy < 48; dy++) {
        int ya_q4 = (dy * ch * 16) / 48;
        int yb_q4 = ((dy + 1) * ch * 16) / 48;
        if (yb_q4 <= ya_q4) yb_q4 = ya_q4 + 16;
        int sy0 = ya_q4 >> 4;
        int sy1 = (yb_q4 - 1) >> 4;
        if (sy0 >= ch) sy0 = ch - 1;
        if (sy1 >= ch) sy1 = ch - 1;

        uint32_t v_acc[160];
        for (int dx = 0; dx < 160; dx++) v_acc[dx] = 0;
        uint32_t wy_sum = 0;

        for (int sy = sy0; sy <= sy1; sy++) {
            int lo = (sy << 4) < ya_q4 ? ya_q4 : (sy << 4);
            int hi = ((sy + 1) << 4) > yb_q4 ? yb_q4 : ((sy + 1) << 4);
            int wy = hi - lo;
            int yy = y0 + sy;
            if (yy > 239) yy = 239;
            if (yy != cached_yy) {
                project_row_160(src_320x240 + yy * 320 + x0, cw, cached_proj, h_wsum);
                cached_yy = yy;
            }
            for (int dx = 0; dx < 160; dx++) v_acc[dx] += cached_proj[dx] * (uint32_t)wy;
            wy_sum += (uint32_t)wy;
        }
        int8_t *row_d = dst + dy * 160;
        for (int dx = 0; dx < 160; dx++) {
            uint32_t denom = (uint32_t)h_wsum[dx] * wy_sum;
            uint8_t g = (uint8_t)((v_acc[dx] + (denom >> 1)) / denom);
            row_d[dx] = (int8_t)(g ^ 0x80u);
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
    lpr_det_t cand[LPR_MAX_CAND];
    uint8_t alive[LPR_MAX_CAND];
    int n_cand = 0;

    for (int gy = 0; gy < 8; gy++) {
        for (int gx = 0; gx < 10; gx++) {
            int cell = gy * 10 + gx;
            int8_t q0 = logits_5x8x10[cell];
            if (q0 >= LPR_DET_LOGIT_THR && n_cand < LPR_MAX_CAND) {
                int8_t q1 = logits_5x8x10[80  + cell];
                int8_t q2 = logits_5x8x10[160 + cell];
                int8_t q3 = logits_5x8x10[240 + cell];
                int8_t q4 = logits_5x8x10[320 + cell];

                int score = LPR_SIG_LUT[q0 + 128];
                int sx    = LPR_SIG_LUT[q1 + 128];
                int sy    = LPR_SIG_LUT[q2 + 128];
                int bw    = LPR_EXW_LUT[q3 + 128];
                int bh    = LPR_EXH_LUT[q4 + 128];

                int cx_q4 = (gx << 8) + sx;
                int cy_q4 = (gy << 8) + sy;
                int hw_q4 = bw << 3;
                int hh_q4 = bh << 3;

                int x0 = ((cx_q4 - hw_q4) * 2 + 8) >> 4;
                int x1 = ((cx_q4 + hw_q4) * 2 + 8) >> 4;
                int y0 = ((cy_q4 - hh_q4) * 240 + 1024) >> 11;
                int y1 = ((cy_q4 + hh_q4) * 240 + 1024) >> 11;

                /* +5% rounded safety margin on all 4 borders */
                int px = (x1 - x0 + 10) / 20;
                int py = (y1 - y0 + 10) / 20;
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

/* Sub-pixel 1280x720 HD bounding-box decoder (avoids /4*4 grid quantization) */
int lpr_decode_plate_hd(const int8_t *logits_5x8x10, int center,
                        int16_t *hx0, int16_t *hy0, int16_t *hx1, int16_t *hy1,
                        lpr_det_t *out_dets, int max_dets)
{
    lpr_det_t cand[LPR_MAX_CAND];
    int16_t cx0[LPR_MAX_CAND], cy0[LPR_MAX_CAND], cx1[LPR_MAX_CAND], cy1[LPR_MAX_CAND];
    uint8_t alive[LPR_MAX_CAND];
    int n_cand = 0;
    int ox = center ? 320 : 0;
    int oy = center ? 180 : 0;
    int rw = center ? 640 : 1280;
    int rh = center ? 360 : 720;

    for (int gy = 0; gy < 8; gy++) {
        for (int gx = 0; gx < 10; gx++) {
            int cell = gy * 10 + gx;
            int8_t q0 = logits_5x8x10[cell];
            if (q0 >= LPR_DET_LOGIT_THR && n_cand < LPR_MAX_CAND) {
                int score = LPR_SIG_LUT[q0 + 128];
                int sx    = LPR_SIG_LUT[logits_5x8x10[80  + cell] + 128];
                int sy    = LPR_SIG_LUT[logits_5x8x10[160 + cell] + 128];
                int bw    = LPR_EXW_LUT[logits_5x8x10[240 + cell] + 128];
                int bh    = LPR_EXH_LUT[logits_5x8x10[320 + cell] + 128];

                int cx_q8 = (gx << 12) + (sx << 4);
                int cy_q8 = (gy << 12) + (sy << 4);
                int hw_q8 = bw << 7;
                int hh_q8 = bh << 7;

                int x0_hd = ox + ((cx_q8 - hw_q8) * rw) / (160 * 256);
                int x1_hd = ox + ((cx_q8 + hw_q8) * rw) / (160 * 256);
                int y0_hd = oy + ((cy_q8 - hh_q8) * rh) / (128 * 256);
                int y1_hd = oy + ((cy_q8 + hh_q8) * rh) / (128 * 256);

                int w_raw = x1_hd - x0_hd;
                int h_raw = y1_hd - y0_hd;
                /* A large two-line prediction already contains ample border.
                 * Further padding includes the hand/background and shrinks the ink. */
                int large_card = w_raw >= 280 && h_raw >= 200 && w_raw < 2 * h_raw;
                int px = large_card ? 0 : (w_raw + 10) / 20;
                int py = large_card ? 0 : (h_raw + 10) / 20;
                x0_hd -= px; x1_hd += px;
                y0_hd -= py; y1_hd += py;
                if (x0_hd < 0) x0_hd = 0;
                if (y0_hd < 0) y0_hd = 0;
                if (x1_hd > 1280) x1_hd = 1280;
                if (y1_hd > 720)  y1_hd = 720;
                if (x1_hd < x0_hd + 8) x1_hd = (x0_hd + 8 <= 1280) ? (x0_hd + 8) : 1280;
                if (y1_hd < y0_hd + 8) y1_hd = (y0_hd + 8 <= 720)  ? (y0_hd + 8) : 720;

                cx0[n_cand] = (int16_t)x0_hd;
                cy0[n_cand] = (int16_t)y0_hd;
                cx1[n_cand] = (int16_t)x1_hd;
                cy1[n_cand] = (int16_t)y1_hd;

                int ox0 = (x0_hd + 2) / 4;
                int oy0 = (y0_hd + 1) / 3;
                int ox1 = (x1_hd + 2) / 4;
                int oy1 = (y1_hd + 1) / 3;
                if (ox1 > 319) ox1 = 319;
                if (oy1 > 239) oy1 = 239;

                cand[n_cand].x0 = (int16_t)ox0;
                cand[n_cand].y0 = (int16_t)oy0;
                cand[n_cand].x1 = (int16_t)ox1;
                cand[n_cand].y1 = (int16_t)oy1;
                cand[n_cand].score = (uint16_t)score;
                cand[n_cand].text_len = 0;
                cand[n_cand].text[0] = '\0';
                alive[n_cand] = 1;
                n_cand++;
            }
        }
    }

    for (int i = 0; i < n_cand; i++) {
        int best = i;
        for (int j = i + 1; j < n_cand; j++) {
            if (cand[j].score > cand[best].score) best = j;
        }
        if (best != i) {
            lpr_det_t t = cand[i]; cand[i] = cand[best]; cand[best] = t;
            int16_t s;
            s = cx0[i]; cx0[i] = cx0[best]; cx0[best] = s;
            s = cy0[i]; cy0[i] = cy0[best]; cy0[best] = s;
            s = cx1[i]; cx1[i] = cx1[best]; cx1[best] = s;
            s = cy1[i]; cy1[i] = cy1[best]; cy1[best] = s;
        }
    }

    int n_keep = 0;
    for (int i = 0; i < n_cand && n_keep < max_dets; i++) {
        if (!alive[i]) continue;
        hx0[n_keep] = cx0[i]; hy0[n_keep] = cy0[i];
        hx1[n_keep] = cx1[i]; hy1[n_keep] = cy1[i];
        out_dets[n_keep++] = cand[i];
        for (int j = i + 1; j < n_cand; j++) {
            if (!alive[j]) continue;
            int ix0 = (cx0[i] > cx0[j]) ? cx0[i] : cx0[j];
            int iy0 = (cy0[i] > cy0[j]) ? cy0[i] : cy0[j];
            int ix1 = (cx1[i] < cx1[j]) ? cx1[i] : cx1[j];
            int iy1 = (cy1[i] < cy1[j]) ? cy1[i] : cy1[j];
            if (ix1 > ix0 && iy1 > iy0) {
                int inter = (ix1 - ix0) * (iy1 - iy0);
                int uni = (cx1[i] - cx0[i]) * (cy1[i] - cy0[i])
                        + (cx1[j] - cx0[j]) * (cy1[j] - cy0[j]) - inter;
                if (uni > 0 && (inter * 100) / uni >= 45) alive[j] = 0;
            }
        }
    }
    return n_keep;
}

void lpr_ctc_unpack_q4(const int8_t *logits_64x2x30, int16_t lg_q4[60][32])
{
    for (int half = 0; half < 2; half++) {
        int ch_off  = (half == 0) ? 0  : 32;
        int row_off = (half == 0) ? 0  : 30;
        for (int t = 0; t < 30; t++) {
            int tt = half * 30 + t;
            for (int c = 0; c < 32; c++) {
                lg_q4[tt][c] = (int16_t)(logits_64x2x30[(ch_off + c) * 60 + row_off + t] * 16);
            }
        }
    }
}

static int32_t score_vn_tpl_slice(const int16_t lg_q4[60][32], const int *seg_t,
                                  int off, int len, const char *tpl, int *out_c)
{
    int32_t s = 0;
    for (int i = 0; i < len; i++) {
        int pt = seg_t[off + i];
        int lo = (tpl[i] == 'L') ? 10 : 0;
        int hi = (tpl[i] == 'D') ? 10 : 31;
        int bc = lo, bv = -32768;
        for (int c = lo; c < hi; c++) {
            if (i == 0 && c == 0) continue; /* VN province code first digit is 1..9 */
            int v = lg_q4[pt][c];
            if (v > bv) { bv = v; bc = c; }
        }
        out_c[i] = bc;
        s += bv;
    }
    return s;
}

/* Noise-pruned + Vietnamese civil plate grammar CTC decoder on Q4 [60][32] logits */
int lpr_ctc_decode_q4_vn(const int16_t lg_q4[60][32], int use_vn_prior,
                         char *out_str, int max_len, uint16_t *out_conf)
{
    int seg_t[20], seg_c[20], seg_len[20], seg_margin[20];
    int n_seg = 0, prev = -1;
    if (out_conf) *out_conf = 0;
    if (max_len <= 0) return 0;

    for (int t = 0; t < 60; t++) {
        int bc = 0;
        int bv = -32768;
        for (int c = 0; c < 32; c++) {
            int v = lg_q4[t][c];
            if (v > bv) { bv = v; bc = c; }
        }
        int blank_v = lg_q4[t][LPR_CTC_BLANK];
        if (bc != LPR_CTC_BLANK && bc < LPR_ALPHABET_LEN) {
            int m = bv - blank_v;
            if (bc == prev && n_seg > 0) {
                seg_len[n_seg - 1]++;
                if (m > seg_margin[n_seg - 1]) {
                    seg_margin[n_seg - 1] = m;
                    seg_t[n_seg - 1] = t;
                }
            } else if (n_seg < 20) {
                seg_t[n_seg]      = t;
                seg_c[n_seg]      = bc;
                seg_len[n_seg]    = 1;
                seg_margin[n_seg] = m;
                n_seg++;
            }
        }
        prev = bc;
    }

    /* The OCR head emits a 1-line plate entirely in the top CTC row (t < 30) and splits a 2-line
     * motorbike plate across both rows (measured on rendered 1-/2-line plates). The spike pruning
     * and 9->8 strip below exist only for 1-line car plates; on 2-line 9..10-char plates they
     * would delete real characters, so they are disabled when both rows carry characters. */
    int n_bot = 0;
    for (int i = 0; i < n_seg; i++) n_bot += (seg_t[i] >= 30);
    int two_line = (n_bot >= 3 && (n_seg - n_bot) >= 2);

    /* Prune weak 1-column border/split noise spikes when > 8 segments (1-line plates only) */
    while (use_vn_prior && !two_line && n_seg > 8) {
        int min_i = -1, min_m = 0x7FFFFFFF;
        for (int i = 0; i < n_seg; i++) {
            int eff_m = seg_margin[i] + (seg_len[i] - 1) * 96
                      - ((i == 0 || i == n_seg - 1) ? 64 : 0);
            if (eff_m < min_m) { min_m = eff_m; min_i = i; }
        }
        if (min_i >= 0 && min_m <= 192) {
            for (int i = min_i; i < n_seg - 1; i++) {
                seg_t[i]      = seg_t[i + 1];
                seg_c[i]      = seg_c[i + 1];
                seg_len[i]    = seg_len[i + 1];
                seg_margin[i] = seg_margin[i + 1];
            }
            n_seg--;
        } else {
            break;
        }
    }

    /* Strip 1-column left/right border screw spikes that shifted an 8-char DDLDDDDD plate to 9 */
    if (use_vn_prior && !two_line && n_seg == 9) {
        int dummy[16];
        int32_t s9a = score_vn_tpl_slice(lg_q4, seg_t, 0, 9, "DDLDDDDDD", dummy);
        int32_t s9b = score_vn_tpl_slice(lg_q4, seg_t, 0, 9, "DDLLDDDDD", dummy);
        int32_t s9  = (s9a > s9b) ? s9a : s9b;
        if (seg_len[0] == 1 && seg_t[0] <= 6 && seg_c[3] >= 10 && seg_c[2] < 10) {
            int32_t s8_drop0 = score_vn_tpl_slice(lg_q4, seg_t, 1, 8, "DDLDDDDD", dummy);
            if (s8_drop0 + seg_margin[0] + 128 >= s9) {
                for (int i = 0; i < 8; i++) {
                    seg_t[i]      = seg_t[i + 1];
                    seg_c[i]      = seg_c[i + 1];
                    seg_len[i]    = seg_len[i + 1];
                    seg_margin[i] = seg_margin[i + 1];
                }
                n_seg = 8;
            }
        } else if (seg_len[8] == 1 && seg_t[8] >= 53 && seg_c[2] >= 10 && seg_c[3] < 10) {
            if (seg_margin[8] <= 480) {
                n_seg = 8;
            }
        }
    }

    if (n_seg > max_len - 1) n_seg = max_len - 1;
    int sum_m = 0;
    for (int i = 0; i < n_seg; i++) {
        sum_m += (seg_margin[i] > 0) ? seg_margin[i] : 0;
    }
    if (out_conf) {
        int avg_q4 = (n_seg > 0) ? (sum_m / n_seg) : 0;
        if (avg_q4 > 4095) avg_q4 = 4095;
        *out_conf = (uint16_t)avg_q4;
    }

    if (!use_vn_prior || n_seg < 7 || n_seg > 9) {
        for (int i = 0; i < n_seg; i++) out_str[i] = LPR_ALPHABET[seg_c[i]];
        out_str[n_seg] = '\0';
        return n_seg;
    }

    const char *tpls[2];
    int n_tpl = (n_seg == 7) ? 1 : 2;
    if (n_seg == 7) {
        tpls[0] = "DDLDDDD";
    } else if (n_seg == 8) {
        tpls[0] = "DDLDDDDD";
        tpls[1] = "DDLLDDDD";
    } else {
        tpls[0] = "DDLDDDDDD";
        tpls[1] = "DDLLDDDDD";
    }
    /* Motorbike series can end in a letter or digit. A digit bonus here
     * was turning a slightly stronger B into an 8 on two-line cards. */
    int prior_q4_0 = (n_seg == 8) ? 96 : 0;
    int32_t raw_sum = 0;
    for (int i = 0; i < n_seg; i++) raw_sum += lg_q4[seg_t[i]][seg_c[i]];

    int32_t best_sum = -0x3FFFFFFF;
    int32_t best_raw_tpl = -0x3FFFFFFF;
    int best_chars[16];
    for (int tp = 0; tp < n_tpl; tp++) {
        int tc[16];
        int pbonus = (tp == 0) ? prior_q4_0 : 0;
        int32_t s = score_vn_tpl_slice(lg_q4, seg_t, 0, n_seg, tpls[tp], tc);
        if (s + pbonus > best_sum) {
            best_sum     = s + pbonus;
            best_raw_tpl = s;
            for (int i = 0; i < n_seg; i++) best_chars[i] = tc[i];
        }
    }

    int use_tpl = (best_raw_tpl + 384 >= raw_sum); /* within 24 INT8 units of unconstrained max */
    for (int i = 0; i < n_seg; i++) {
        out_str[i] = LPR_ALPHABET[use_tpl ? best_chars[i] : seg_c[i]];
    }
    out_str[n_seg] = '\0';
    return n_seg;
}

int lpr_ctc_decode_vn(const int8_t *logits_64x2x30, char *out_str,
                      int max_len, uint16_t *out_conf)
{
    int16_t lg_q4[60][32];
    lpr_ctc_unpack_q4(logits_64x2x30, lg_q4);
    return lpr_ctc_decode_q4_vn(lg_q4, 1, out_str, max_len, out_conf);
}

int lpr_ctc_greedy_decode(const int8_t *logits_64x2x30, char *out_str, int max_len)
{
    int16_t lg_q4[60][32];
    lpr_ctc_unpack_q4(logits_64x2x30, lg_q4);
    return lpr_ctc_decode_q4_vn(lg_q4, 0, out_str, max_len, 0);
}

/* -----------------------------------------------------------------------------
 * Bit-Exact INT8 CPU CNN Reference Runner (matches lpr_cnn_core.v 100%)
 * -------------------------------------------------------------------------- */
static inline int8_t requant_int8(int32_t acc, uint16_t mult, uint8_t shift, int relu)
{
    int64_t prod = (int64_t)acc * (int64_t)mult;
    int64_t rnd  = (shift > 0) ? ((int64_t)1 << (shift - 1)) : 0;
    int64_t rq   = (prod + rnd) >> shift;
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
