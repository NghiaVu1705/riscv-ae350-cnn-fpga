/* Native host bit-exact verifier for C firmware (lpr_core.c) vs Data/Models/lpr_weights.bin & golden hex */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "lpr_core.h"

static int load_hex8(const char *path, int8_t *buf, int expected)
{
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    int n = 0;
    unsigned int v = 0;
    while (n < expected && fscanf(f, "%x", &v) == 1) {
        buf[n++] = (int8_t)(v & 0xFFu);
    }
    fclose(f);
    return n;
}

int main(int argc, char **argv)
{
    const char *models_dir = (argc > 1) ? argv[1] : "../../Data/Models";
    char path[512];

    /* 1. Load unified lpr_weights.bin */
    snprintf(path, sizeof(path), "%s/lpr_weights.bin", models_dir);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    if (fread(raw, 1, (size_t)fsz, f) != (size_t)fsz) { fclose(f); free(raw); return 1; }
    fclose(f);

    if (memcmp(raw, "LPRW", 4) != 0) { fprintf(stderr, "Bad LPRW magic\n"); return 1; }
    uint32_t desc_off, data_off;
    memcpy(&desc_off, raw + 12, 4);
    memcpy(&data_off, raw + 16, 4);

    const lpr_layer_desc_t *descs = (const lpr_layer_desc_t *)(raw + desc_off);
    const uint32_t *weights       = (const uint32_t *)(raw + data_off);

    static int8_t ping[65536], pong[65536], gold[65536];
    int errors = 0;

    /* 2. Verify PlateNet-T+ (6 layers, 160x128 -> 5x8x10 = 400 B in Ping) */
    snprintf(path, sizeof(path), "%s/rtl_hex/golden_det_in.hex", models_dir);
    if (load_hex8(path, ping, 160 * 128) != 160 * 128) return 1;
    snprintf(path, sizeof(path), "%s/rtl_hex/golden_det_out.hex", models_dir);
    if (load_hex8(path, gold, 400) != 400) return 1;

    lpr_cnn_run_model_cpu(descs, weights, 0, 6, ping, pong);
    int mism = 0;
    for (int i = 0; i < 400; i++) {
        if (ping[i] != gold[i]) mism++;
    }
    if (mism == 0) {
        printf("[PASS] C CPU Baseline PlateNet-T+ : 400/400 bytes BIT-EXACT (0 mismatches!)\n");
    } else {
        printf("[FAIL] C CPU Baseline PlateNet-T+ : %d/400 mismatched!\n", mism);
        errors += mism;
    }

    lpr_det_t dets[LPR_MAX_DETS];
    int n_det = lpr_decode_plate_nms(ping, dets, LPR_MAX_DETS);
    printf("       Decoded boxes via LUT+NMS  : %d box(es)", n_det);
    for (int i = 0; i < n_det; i++) {
        printf(" [(%d,%d)-(%d,%d) sc=%u]", dets[i].x0, dets[i].y0, dets[i].x1, dets[i].y1, dets[i].score);
    }
    printf("\n");

    /* 3. Verify PlateOCR_CTC (7 layers, 160x48 -> 64x2x30 = 3840 B in Pong) */
    snprintf(path, sizeof(path), "%s/rtl_hex/golden_ocr_in.hex", models_dir);
    if (load_hex8(path, ping, 160 * 48) != 160 * 48) return 1;
    snprintf(path, sizeof(path), "%s/rtl_hex/golden_ocr_out.hex", models_dir);
    if (load_hex8(path, gold, 3840) != 3840) return 1;

    lpr_cnn_run_model_cpu(descs, weights, 6, 7, ping, pong);
    mism = 0;
    for (int i = 0; i < 3840; i++) {
        if (pong[i] != gold[i]) mism++;
    }
    if (mism == 0) {
        printf("[PASS] C CPU Baseline PlateOCR_CTC: 3840/3840 bytes BIT-EXACT (0 mismatches!)\n");
    } else {
        printf("[FAIL] C CPU Baseline PlateOCR_CTC: %d/3840 mismatched!\n", mism);
        errors += mism;
    }

    char plate_txt[16];
    int tlen = lpr_ctc_greedy_decode(pong, plate_txt, 16);
    if (tlen != 8 || strcmp(plate_txt, "47A54453")) {
        fprintf(stderr, "[FAIL] Unexpected golden OCR: %s\n", plate_txt);
        free(raw);
        return 1;
    }
    printf("[PASS] C Greedy CTC Decode        : '%s' (len=%d)\n", plate_txt, tlen);

    free(raw);
    return errors ? 1 : 0;
}
