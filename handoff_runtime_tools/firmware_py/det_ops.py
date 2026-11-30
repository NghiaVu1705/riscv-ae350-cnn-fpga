# det_ops.py - hau xu ly Mo hinh 1 (PlateNet-T): giai ma luoi bang LUT + NMS, toan so nguyen.
# Dau vao: logits int8 CHW [5][8][10] (obj, x, y, w, h), dia chi t + c*80 + gy*10 + gx.
# LUT (2560 byte, 5 bang x 256 u16, chi so = q + 128): obj@0 (Q16) | x@512, y@1024 (Q8, lech trong o 16 px)
#   | w@1536, h@2048 (don vi 1/16 px, da kep t trong [-3, 3]). PC sinh LUT tu thang luong tu (ref_ops.make_det_lut).
# Dau ra tai res: u16 so box, roi moi box 5 x int16: score(Q16), x0, y0, x1, y1 (Q5 = 1/32 px, khung 160x128).
BIAS = 16384
CAND = 0x00153000

def iou_suppress(ax0, ay0, ax1, ay1, c):
    bx0 = mem16[c + 2]
    by0 = mem16[c + 4]
    bx1 = mem16[c + 6]
    by1 = mem16[c + 8]
    x0 = ax0
    if bx0 > x0:
        x0 = bx0
    x1 = ax1
    if bx1 < x1:
        x1 = bx1
    y0 = ay0
    if by0 > y0:
        y0 = by0
    y1 = ay1
    if by1 < y1:
        y1 = by1
    if x1 <= x0:
        return 0
    if y1 <= y0:
        return 0
    inter = (x1 - x0) * (y1 - y0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    if 2 * inter >= union:
        return 1
    return 0

def post_det(lut, t, res, kmax):
    n = 0
    for gy in range(8):
        for gx in range(10):
            cell = gy * 10 + gx
            io = mem8[t + cell] ^ 128
            if io >= 128:
                a = CAND + n * 10
                ix = mem8[t + 80 + cell] ^ 128
                iy = mem8[t + 160 + cell] ^ 128
                iw = mem8[t + 240 + cell] ^ 128
                ih = mem8[t + 320 + cell] ^ 128
                cx = (gx << 8) + mem16[lut + 512 + (ix << 1)]
                cy = (gy << 8) + mem16[lut + 1024 + (iy << 1)]
                w = mem16[lut + 1536 + (iw << 1)]
                h = mem16[lut + 2048 + (ih << 1)]
                mem16[a] = mem16[lut + (io << 1)]
                mem16[a + 2] = BIAS + 2 * cx - w
                mem16[a + 4] = BIAS + 2 * cy - h
                mem16[a + 6] = BIAS + 2 * cx + w
                mem16[a + 8] = BIAS + 2 * cy + h
                n += 1
    cnt = 0
    done = 0
    while done == 0:
        if cnt >= kmax:
            done = 1
        else:
            bs = 0
            bi = 0
            for i in range(n):
                s = mem16[CAND + i * 10]
                if s > bs:
                    bs = s
                    bi = i
            if bs == 0:
                done = 1
            else:
                b = CAND + bi * 10
                o = res + 2 + cnt * 10
                mem16[o] = bs
                for k in range(1, 5):
                    mem16[o + (k << 1)] = (mem16[b + (k << 1)] - BIAS) & 65535
                ax0 = mem16[b + 2]
                ay0 = mem16[b + 4]
                ax1 = mem16[b + 6]
                ay1 = mem16[b + 8]
                mem16[b] = 0
                cnt += 1
                for i in range(n):
                    c = CAND + i * 10
                    if mem16[c] != 0:
                        if iou_suppress(ax0, ay0, ax1, ay1, c) == 1:
                            mem16[c] = 0
    mem16[res] = cnt
    return cnt

# box (score, x0, y0, x1, y1 Q5, khung 160x128) -> 4 x u16 toa do khung 320x240: x0,y0 lam tron xuong, x1,y1 len, kep bien
def box_to_frame(bx, out):
    x0 = mem16[bx + 2]
    y0 = mem16[bx + 4]
    x1 = mem16[bx + 6]
    y1 = mem16[bx + 8]
    if x0 >= 32768:
        x0 = 0
    if y0 >= 32768:
        y0 = 0
    if x1 >= 32768:
        x1 = 0
    if y1 >= 32768:
        y1 = 0
    xf = (x1 + 15) >> 4
    if xf > FRAME_W:
        xf = FRAME_W
    yf = (y1 * 15 + 255) >> 8
    if yf > FRAME_H:
        yf = FRAME_H
    mem16[out] = x0 >> 4
    mem16[out + 2] = (y0 * 15) >> 8
    mem16[out + 4] = xf
    mem16[out + 6] = yf