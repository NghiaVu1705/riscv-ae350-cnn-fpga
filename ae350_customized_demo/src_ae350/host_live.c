/* Run the same live C pipeline on a host, replacing only MMIO and the CNN
 * runner. No hardware addresses are dereferenced in the replay path. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "ae350.h"
#include "lpr_core.h"

static const uint16_t *host_frame;
static const void *host_desc, *host_weights;
static int8_t host_ping[65536], host_pong[65536];
static uint32_t osd[32];
static int released;
static void host_write(uint32_t addr, uint32_t value)
{
    if (addr == VID_REG_SNAPSHOT && !value) released++;
    if (addr >= VID_REG_CTRL && addr < VID_REG_CTRL + sizeof(osd))
        osd[(addr - VID_REG_CTRL) / 4] = value;
}

static uint32_t host_read(uint32_t addr)
{
    return addr == VID_REG_STATUS ? 0xca56001du : UART_LSR_THRE;
}

#undef VID_HD_FRAME_BASE
#undef CNN_DESC_RAM_BASE
#undef CNN_WEIGHT_RAM_BASE
#undef DDR_CPU_PING_ADDR
#undef DDR_CPU_PONG_ADDR
#define VID_HD_FRAME_BASE host_frame
#define CNN_DESC_RAM_BASE host_desc
#define CNN_WEIGHT_RAM_BASE host_weights
#define DDR_CPU_PING_ADDR ((uintptr_t)host_ping)
#define DDR_CPU_PONG_ADDR ((uintptr_t)host_pong)
#define reg_write host_write
#define reg_read host_read
#define main firmware_main
#include "lpr_main.c"
#undef main

int host_live_frame(const uint16_t *image, const void *desc, const void *weights,
                    int reset, int *box, char *text)
{
    if (reset) tracker_reset();
    host_frame = image;
    host_desc = desc;
    host_weights = weights;
    released = 0;
    run_lpr_pipeline(1, CMD_RUN_LPR, 0, 1, 1);
    assert(released == 1);
    text[0] = 0;
    if (osd[2]) {
        box[0] = g_trk.hx0; box[1] = g_trk.hy0;
        box[2] = g_trk.hx1; box[3] = g_trk.hy1;
        int len = (osd[6] >> 8) & 15;
        assert(len <= 12);
        memcpy(text, &osd[7], len);
        text[len] = 0;
    }
    return (int)osd[2];
}

#ifdef HOST_TEST
static void vote(const char *raw, int conf, const char *expected)
{
    char text[16];
    int n = stabilizer_vote_update(raw, (int)strlen(raw), 190, conf, text);
    assert(n == (int)strlen(expected) && !strcmp(text, expected));
}

int main(void)
{
    tracker_reset();
    vote("1294B822385", 600, "");
    vote("43AB22985", 30, "");
    vote("43AB22985", 600, "");
    vote("43A822985", 580, "");
    vote("43AB22985", 600, "43AB22985");
    vote("43AB2298", 310, "43AB22985");
    vote("99E122268", 700, "43AB22985");
    vote("99E122268", 700, "99E122268");
    for (int i = 0; i < 4; ++i) vote("", 0, "99E122268");
    vote("", 0, "");
    tracker_reset();
    vote("51F97022", 630, "");
    vote("59A12345", 600, "");
    vote("59A12345", 600, "59A12345");

    uint32_t bad[] = {255, 1, 0, 1024};
    assert(!valid_request(CMD_LOAD_DESC, 0, bad));
    assert(!valid_request(CMD_LOAD_DESC, 12, bad));
    assert(valid_request(CMD_LOAD_DESC, 8, bad));
    assert(!valid_request(CMD_RUN_CNN_RAW, 16, bad));
    assert(!valid_request(CMD_RUN_LPR, 0, bad));
    assert(valid_request(CMD_RUN_LPR, 76800, bad));

    static uint16_t image[1280 * 720];
    static uint8_t low[320 * 240];
    /* Four blank inputs. The box survives three misses even without a
     * confirmed string, then expires. Every early exit must unpin once. */
    static const lpr_layer_desc_t no_layers[13];
    static const uint32_t dummy_weights[1];
    tracker_reset();
    g_trk.active = 1;
    for (int i = 0; i < 4; ++i) {
        int box[4];
        char text[16];
        int visible = host_live_frame(image, no_layers, dummy_weights, 0, box, text);
        assert(visible == (i < 3) && text[0] == 0);
    }
    int8_t crop[OCR_PIXELS];
    lpr_crop_resize_160x48_int8(low, 319, 239, 320, 240, crop);
    for (int i = 0; i < 1280 * 720; ++i) image[i] = (uint16_t)(i * 17);
    /* Odd x, right edge, and both the aligned body and unpaired tail. */
    for (int x = 1119; x <= 1120; ++x) {
        lpr_hd_crop_160x48_px(image, x, 672, x+160, 720, crop);
        for (int i = 0; i < OCR_PIXELS; ++i)
            assert(((uint8_t)crop[i] ^ 128) == lpr_hd_gray_at(image, x+i%160, 672+i/160));
    }
    int8_t logits[400] = {0};
    for (int i = 0; i < 80; ++i) logits[i] = 4;
    logits[79] = 60;
    lpr_det_t dets[8];
    int16_t coords[4][8];
    int n = lpr_decode_plate_hd(logits, 0, coords[0], coords[1], coords[2], coords[3], dets, 8);
    assert(n > 0 && n <= 8 && coords[0][0] > 1000);
    puts("[PASS] Live vote, dropout hold/release, invalid packets, crop edges and 80 detector cells");
    return 0;
}
#endif
