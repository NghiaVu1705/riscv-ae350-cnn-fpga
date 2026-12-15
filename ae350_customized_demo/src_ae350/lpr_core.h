/* Portable pure-integer LPR ops + bit-exact INT8 CPU CNN baseline (AE350 & Host PC) */
#ifndef LPR_CORE_H
#define LPR_CORE_H

#include <stdint.h>

#define LPR_MAX_DETS 8

typedef struct {
    int16_t  x0, y0, x1, y1;
    uint16_t score;
    uint16_t text_len;
    char     text[16];
} lpr_det_t;

typedef struct {
    uint32_t w[8]; /* 32-byte hardware layer descriptor (matches lpr_cnn_core.v 1:1) */
} lpr_layer_desc_t;

/* CRC16-CCITT-FALSE (poly 0x1021, init 0xFFFF) */
uint16_t lpr_crc16(const uint8_t *data, uint32_t len);
uint16_t lpr_crc16_update(uint16_t crc, uint8_t b);

/* Pure-integer image pre-processing (BT.601 + Q4 INTER_AREA anti-aliased resampling) */
void lpr_rgb565_to_gray(const uint16_t *src, uint8_t *dst, int w, int h);
void lpr_hd_detector_input(const volatile uint16_t *rgb565, int8_t *dst, int center);
void lpr_hd_map_center_dets(lpr_det_t *dets, int n_det);
void lpr_hd_crop_160x48(const volatile uint16_t *rgb565, int x0, int y0,
                        int x1, int y1, int8_t *dst);
void lpr_hd_crop_160x48_px(const volatile uint16_t *rgb565, int hx0, int hy0,
                           int hx1, int hy1, int8_t *dst);
void lpr_resize_320x240_to_160x128_int8(const uint8_t *src, int8_t *dst);
void lpr_crop_resize_160x48_int8(const uint8_t *src_320x240,
                                 int x0, int y0, int x1, int y1,
                                 int8_t *dst);

/* Pure-integer post-processing (sub-pixel HD NMS + VN grammar-aware CTC decode) */
int  lpr_decode_plate_nms(const int8_t *logits_5x8x10, lpr_det_t *out_dets, int max_dets);
int  lpr_decode_plate_hd(const int8_t *logits_5x8x10, int center,
                         int16_t *hx0, int16_t *hy0, int16_t *hx1, int16_t *hy1,
                         lpr_det_t *out_dets, int max_dets);
int  lpr_ctc_greedy_decode(const int8_t *logits_64x2x30, char *out_str, int max_len);
void lpr_ctc_unpack_q4(const int8_t *logits_64x2x30, int16_t lg_q4[60][32]);
int  lpr_ctc_decode_q4_vn(const int16_t lg_q4[60][32], int use_vn_prior,
                          char *out_str, int max_len, uint16_t *out_conf);
int  lpr_ctc_decode_vn(const int8_t *logits_64x2x30, char *out_str,
                       int max_len, uint16_t *out_conf);

/* Number of RGB565 halfwords read from the pinned DDR3 snapshot (board cost diagnostic) */
extern uint32_t lpr_hd_reads;
uint8_t lpr_hd_gray_at(const volatile uint16_t *rgb565, int x, int y);

/* Bit-exact INT8 CPU CNN runner (100% matches Verilog RTL & Python Golden Model) */
void lpr_cnn_run_layer_cpu(const lpr_layer_desc_t *desc,
                           const uint32_t *weight_bsram,
                           const int8_t *in_buf,
                           int8_t *out_buf);

void lpr_cnn_run_model_cpu(const lpr_layer_desc_t *desc_table,
                           const uint32_t *weight_bsram,
                           int desc_base,
                           int n_layer,
                           int8_t *ping_buf,
                           int8_t *pong_buf);

#endif /* LPR_CORE_H */
