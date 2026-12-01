/* Zero-float preprocessing, 6-row zero-dead-zone vertical half-pool (y=0..5 & y=6..11),
 * and CTC/VN decoders for RISC-V AE350.
 *
 * Matches PlateOCRFPGANetV5 (V5HiRes12: 12 plain Conv3x3 SAME layers after RepVGG folding,
 * 243.0 KB weights+bias <= 250 KB, 30.0 KB peak fmap <= 41 KB, T=80 CTC steps).
 */
#ifndef AE350_CTC_DECODE_H
#define AE350_CTC_DECODE_H

#include <stdint.h>

#define PLATE_IN_H       48
#define PLATE_IN_W       160
#define PLATE_IN_PIXELS  (PLATE_IN_H * PLATE_IN_W)
#define PLATE_LO_COUNT   154    /* 2% of 7680 (p2) */
#define PLATE_HI_COUNT   7526   /* 98% of 7680 (p98) */
#define PLATE_MIN_SPAN   64

#define CONV_OUT_C       64
#define CONV_OUT_H       12
#define CONV_OUT_W       40
#define CTC_T_STEPS      80     /* 40 top + 40 bottom */
#define CTC_N_CLASS      32
#define CTC_BLANK_IDX    31
#define CTC_DIGIT_END    10
#define CTC_LETTER_END   31
#define CTC_MAX_OUT      16

static const char AE350_ALPHABET[32] = "0123456789ABCDEFGHKLMNPRSTUVXYZ";

/* Pure-integer per-image p2..p98 contrast stretch: uint8[7680] -> int8[7680] in [-127, 127]. */
static inline void preprocess_plate_p2_p98_i8(const uint8_t *in_u8, int8_t *out_i8) {
    uint16_t hist[256];
    int8_t lut[256];
    for (int i = 0; i < 256; ++i) hist[i] = 0;
    for (int i = 0; i < PLATE_IN_PIXELS; ++i) hist[in_u8[i]]++;

    int cdf = 0, lo = 0, hi = 255;
    int got_lo = 0;
    for (int v = 0; v < 256; ++v) {
        cdf += hist[v];
        if (!got_lo && cdf > PLATE_LO_COUNT) {
            lo = v;
            got_lo = 1;
        }
        if (cdf > PLATE_HI_COUNT) {
            hi = v;
            break;
        }
    }

    int span = hi - lo;
    if (span < PLATE_MIN_SPAN) span = PLATE_MIN_SPAN;
    int mid2 = lo + hi;
    int half_span = span >> 1;

    for (int v = 0; v < 256; ++v) {
        int num = (2 * v - mid2) * 127;
        int q = (num >= 0) ? ((num + half_span) / span) : -((-num + half_span) / span);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        lut[v] = (int8_t)q;
    }
    for (int i = 0; i < PLATE_IN_PIXELS; ++i) {
        out_i8[i] = lut[in_u8[i]];
    }
}

/* 6-row zero-dead-zone vertical half-pool from Conv9 [64, 12, 40] (CHW int8) -> [80, 32] int16 logits:
 *   row0 (t=0..39):  sum_{y=0..5}  conv9[c, y, x]     for c=0..31  (top half 0..23px)
 *   row1 (t=40..79): sum_{y=6..11} conv9[32+c, y, x]  for c=0..31  (bottom half 24..47px)
 * Note: max magnitude is 6 * 127 = 762, easily fits int16_t with zero overflow or division!
 */
static inline void split_head_v5_6row_i16(const int8_t *conv9_chw, int16_t *logits_80x32) {
    const int hw = CONV_OUT_H * CONV_OUT_W;
    for (int x = 0; x < CONV_OUT_W; ++x) {
        int16_t *dst0 = logits_80x32 + x * CTC_N_CLASS;
        int16_t *dst1 = logits_80x32 + (CONV_OUT_W + x) * CTC_N_CLASS;
        for (int c = 0; c < CTC_N_CLASS; ++c) {
            const int8_t *p0 = conv9_chw + c * hw + x;
            const int8_t *p1 = conv9_chw + (32 + c) * hw + 6 * CONV_OUT_W + x;
            int s0 = (int)p0[0] + (int)p0[CONV_OUT_W] + (int)p0[2 * CONV_OUT_W]
                   + (int)p0[3 * CONV_OUT_W] + (int)p0[4 * CONV_OUT_W] + (int)p0[5 * CONV_OUT_W];
            int s1 = (int)p1[0] + (int)p1[CONV_OUT_W] + (int)p1[2 * CONV_OUT_W]
                   + (int)p1[3 * CONV_OUT_W] + (int)p1[4 * CONV_OUT_W] + (int)p1[5 * CONV_OUT_W];
            dst0[c] = (int16_t)s0;
            dst1[c] = (int16_t)s1;
        }
    }
}

static inline int ae350_argmax_range_i16(const int16_t *row, int start, int end) {
    int best_idx = start;
    int best_val = (int)row[start];
    for (int c = start + 1; c < end; ++c) {
        int v = (int)row[c];
        if (v > best_val) {
            best_val = v;
            best_idx = c;
        }
    }
    return best_idx;
}

/* Unconstrained greedy CTC decode on [80, 32] int16_t logits (use for arbitrary 31-class strings). */
static inline int ctc_greedy_decode_i16(const int16_t *logits, char *out_buf) {
    int prev = CTC_BLANK_IDX;
    int len = 0;
    for (int t = 0; t < CTC_T_STEPS; ++t) {
        const int16_t *row = logits + t * CTC_N_CLASS;
        int idx = ae350_argmax_range_i16(row, 0, CTC_N_CLASS);
        if (idx != prev && idx != CTC_BLANK_IDX) {
            if (len < CTC_MAX_OUT - 1) out_buf[len++] = AE350_ALPHABET[idx];
        }
        prev = idx;
    }
    out_buf[len] = '\0';
    return len;
}

/* Constrained VN plate CTC decode on [80, 32] int16_t logits (peak-logit digit/letter disambiguation). */
static inline int ctc_decode_vn_plate_i16(const int16_t *logits, char *out_buf, int allow_2letter) {
    int chars[CTC_MAX_OUT];
    int peaks[CTC_MAX_OUT];
    int prev = CTC_BLANK_IDX;
    int len = 0;
    int cur_best_t = -1;
    int cur_best_val = -32768;

    for (int t = 0; t < CTC_T_STEPS; ++t) {
        const int16_t *row = logits + t * CTC_N_CLASS;
        int idx = ae350_argmax_range_i16(row, 0, CTC_N_CLASS);
        int val = (int)row[idx];
        if (idx != CTC_BLANK_IDX) {
            if (idx == prev) {
                if (val > cur_best_val) {
                    cur_best_val = val;
                    cur_best_t = t;
                }
            } else {
                if (cur_best_t >= 0 && len > 0) peaks[len - 1] = cur_best_t;
                if (len < CTC_MAX_OUT - 1) {
                    chars[len] = idx;
                    peaks[len] = t;
                    len++;
                }
                cur_best_t = t;
                cur_best_val = val;
            }
        }
        prev = idx;
    }
    if (cur_best_t >= 0 && len > 0) peaks[len - 1] = cur_best_t;

    int digit_count = 0;
    for (int i = 0; i < len; ++i) {
        if (chars[i] < CTC_DIGIT_END) digit_count++;
    }

    int valid_8 = (len == 8 && digit_count >= 5);
    int valid_7 = (len == 7 && chars[0] < CTC_DIGIT_END && chars[1] < CTC_DIGIT_END);
    if (valid_8 || valid_7) {
        for (int pos = 0; pos < 2; ++pos) {
            if (chars[pos] >= CTC_DIGIT_END) {
                chars[pos] = ae350_argmax_range_i16(logits + peaks[pos] * CTC_N_CLASS, 0, CTC_DIGIT_END);
            }
        }
        if (chars[2] < CTC_DIGIT_END) {
            chars[2] = ae350_argmax_range_i16(logits + peaks[2] * CTC_N_CLASS, CTC_DIGIT_END, CTC_LETTER_END);
        }
        int start_digit_pos = (allow_2letter && len == 8 && chars[3] >= CTC_DIGIT_END) ? 4 : 3;
        for (int pos = start_digit_pos; pos < len; ++pos) {
            if (chars[pos] >= CTC_DIGIT_END) {
                chars[pos] = ae350_argmax_range_i16(logits + peaks[pos] * CTC_N_CLASS, 0, CTC_DIGIT_END);
            }
        }
    }

    for (int i = 0; i < len; ++i) out_buf[i] = AE350_ALPHABET[chars[i]];
    out_buf[len] = '\0';
    return len;
}

#endif /* AE350_CTC_DECODE_H */
