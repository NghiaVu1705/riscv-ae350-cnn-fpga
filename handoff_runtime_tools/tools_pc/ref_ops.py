"""ref_ops.py - ban tham chieu SO NGUYEN (numpy) cho img_ops.py / post_ops.py tren AE350.

Firmware phai cho ket qua KHOP TUNG BIT voi cac ham o day. Ngoai ra co ban "float" de do do lech
giua so nguyen va cong thuc goc trong Software/Dataset/models.py (decode_plate, ctc_decode).
"""
import math
import numpy as np

ALPHABET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"      # 31 lop, blank = 31
BLANK = 31
FRAME_W, FRAME_H = 320, 240
DET_W, DET_H = 160, 128
OCR_W, OCR_H = 160, 48
BIAS = 16384
DET_SCALES_DEFAULT = (0.05, 0.02, 0.02, 0.03, 0.03)   # chi de thu; thuc te lay tu export_int8


def crc16(data, crc=0xFFFF):
    for b in bytes(data):
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


# ------------------------------------------------------------------ img_ops ----
# mode dau ra (cho anh phat hien/OCR): 0 = zero-centered (pixel XOR 0x80 = pixel - 128, dung cho OCR x/127.5-1),
# 1 = U7 (q = (pixel*127+127)//255, 0..127: dung cho PlateNet-T huan luyen voi x/255), 2 = giu nguyen pixel.
def mode_conv(v, mode):
    v = np.asarray(v, dtype=np.int64)
    if mode == 0:
        return (v ^ 128).astype(np.uint8)
    if mode == 1:
        return ((v * 127 + 127) // 255).astype(np.uint8)
    return v.astype(np.uint8)


def _area_weights(sn, dn):
    W = np.zeros((dn, sn), np.int64)
    for d in range(dn):
        a, b = d * sn, (d + 1) * sn                 # don vi 1/dn
        for j in range(a // dn, (b - 1) // dn + 1):
            W[d, j] = min((j + 1) * dn, b) - max(j * dn, a)
    return W


def resize_area(src, dw, dh, mode=2):
    """Trung binh theo dien tich, so nguyen chinh xac (kieu cv2.INTER_AREA): tong trong so / (sw*sh), lam tron .5 len."""
    sh, sw = src.shape
    num = _area_weights(sh, dh) @ src.astype(np.int64) @ _area_weights(sw, dw).T
    den = sw * sh
    return mode_conv((num + den // 2) // den, mode)


def rgb565_to_gray(words):
    p = np.asarray(words).astype(np.int64)
    r, g, b = (p >> 11) & 31, (p >> 5) & 63, p & 31
    r8, g8, b8 = (r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)
    return ((77 * r8 + 150 * g8 + 29 * b8 + 128) >> 8).astype(np.uint8)


def _axis(sn, dn):
    d = np.arange(dn, dtype=np.int64)
    num = ((2 * d + 1) * sn * 32768) // dn
    f = np.where(num < 32768, 0, num - 32768)
    i = f >> 16
    return i, np.minimum(i + 1, sn - 1), (f >> 8) & 255


def resize_bilinear(src, dw, dh, mode=2):
    """Bilinear so nguyen, tam diem anh (kieu cv2.INTER_LINEAR), trong so 8 bit."""
    sh, sw = src.shape
    xi, x1, wx = _axis(sw, dw)
    yi, y1, wy = _axis(sh, dh)
    s = src.astype(np.int64)
    p00, p01, p10, p11 = s[yi][:, xi], s[yi][:, x1], s[y1][:, xi], s[y1][:, x1]
    wx, wy = wx[None, :], wy[:, None]
    top = p00 * (256 - wx) + p01 * wx
    bot = p10 * (256 - wx) + p11 * wx
    return mode_conv((top * (256 - wy) + bot * wy + 32768) >> 16, mode)


def det_input(frame, mode=1):
    """Khung 320x240 xam -> 160x128 (INTER_AREA nhu train.py), doi sang int8 theo mode (luu duoi dang byte)."""
    return resize_area(frame, DET_W, DET_H, mode)


def crop_ocr(frame, x0, y0, x1, y1, pad):
    """Cat box (toa do khung 320x240, x1/y1 loai tru) + no'i bien pad %, ve 160x48 zero-centered.
    Rong > 160 dung AREA, nguoc lai LINEAR (giong augment.export_real_eval_npz). None neu box hong."""
    x1, y1 = min(x1, FRAME_W), min(y1, FRAME_H)
    if x1 <= x0 or y1 <= y0:
        return None
    px, py = ((x1 - x0) * pad) // 100, ((y1 - y0) * pad) // 100
    nx0 = x0 - px if x0 > px else 0
    ny0 = y0 - py if y0 > py else 0
    nx1, ny1 = min(x1 + px, FRAME_W), min(y1 + py, FRAME_H)
    roi = frame[ny0:ny1, nx0:nx1]
    return (resize_area if roi.shape[1] > OCR_W else resize_bilinear)(roi, OCR_W, OCR_H, 0)


def as_signed(u8):
    return (np.asarray(u8, dtype=np.uint8) ^ 0x80).view(np.int8)


# ----------------------------------------------------------------- post_ocr ----
def ocr_decode(t):
    """t: int8 [64,2,30] (CHW). Tra chuoi. Giu 'prev' xuyen suot 60 buoc nhu models.ctc_decode."""
    t = np.asarray(t, dtype=np.int8)
    seq = np.concatenate([t[:32, 0, :].argmax(0), t[32:, 1, :].argmax(0)])
    out, prev = [], 99
    for i in seq.tolist():
        if i != prev and i != BLANK:
            out.append(ALPHABET[i])
        prev = i
    return "".join(out)


# ----------------------------------------------------------------- post_det ----
def make_det_lut(scales=DET_SCALES_DEFAULT):
    """5 bang x 256 u16 (chi so = q + 128): obj Q16, x/y Q8 (do lech trong o 16 px), w/h don vi 1/16 px."""
    lut = np.zeros((5, 256), np.uint16)
    t0 = np.arange(256) - 128
    for c, s in enumerate(scales):
        t = t0 * s
        sig = 1.0 / (1.0 + np.exp(-t))
        e = np.exp(np.clip(t, -3, 3))
        v = (np.round(sig * 65535), np.round(sig * 256), np.round(sig * 256),
             np.round(32 * e * 16), np.round(12 * e * 16))[c]
        lut[c] = v.astype(np.uint16)
    return lut


def _suppress(a, b):
    iw = min(a[3], b[3]) - max(a[1], b[1])
    ih = min(a[4], b[4]) - max(a[2], b[2])
    if iw <= 0 or ih <= 0:
        return False
    inter = iw * ih
    union = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return 2 * inter >= union


def post_det(lut, tens, kmax=4):
    """tens int8 [5,8,10]. Tra [(score, x0, y0, x1, y1)] toa do Q5 (1/32 px, khung 160x128), da NMS."""
    idx = np.asarray(tens, dtype=np.int8).astype(np.int16) + 128
    cand = []
    for gy in range(8):
        for gx in range(10):
            io = int(idx[0, gy, gx])
            if io < 128:
                continue
            cx = gx * 256 + int(lut[1][idx[1, gy, gx]])
            cy = gy * 256 + int(lut[2][idx[2, gy, gx]])
            w, h = int(lut[3][idx[3, gy, gx]]), int(lut[4][idx[4, gy, gx]])
            cand.append([int(lut[0][io]), 2 * cx - w, 2 * cy - h, 2 * cx + w, 2 * cy + h])
    out = []
    while len(out) < kmax:
        best = -1
        for i, c in enumerate(cand):
            if c[0] > 0 and (best < 0 or c[0] > cand[best][0]):
                best = i
        if best < 0:
            break
        out.append(tuple(cand[best]))
        a = cand[best][:]
        cand[best][0] = 0
        for c in cand:
            if c[0] > 0 and _suppress(a, c):
                c[0] = 0
    return out


def box_to_frame(box):
    """(score,x0,y0,x1,y1) Q5 -> (x0,y0,x1,y1) toa do khung 320x240 (x0,y0 lam tron xuong, x1,y1 len, kep bien)."""
    _, x0, y0, x1, y1 = box
    f = lambda v: 0 if v < 0 else v
    return (f(x0) >> 4, (f(y0) * 15) >> 8,
            min((f(x1) + 15) >> 4, FRAME_W), min((f(y1) * 15 + 255) >> 8, FRAME_H))


def det_float(scales, tens, kmax=4, thr=0.5, nms_iou=0.5):
    """Cong thuc goc (models.decode_plate) tren gia tri da dequantize t = q * scale."""
    t = np.asarray(tens, dtype=np.float64) * np.array(scales)[:, None, None]
    sg = lambda x: 1 / (1 + np.exp(-x))
    dets = []
    for gy in range(8):
        for gx in range(10):
            if sg(t[0, gy, gx]) >= thr:
                dets.append(((gx + sg(t[1, gy, gx])) * 16, (gy + sg(t[2, gy, gx])) * 16,
                             32 * math.exp(max(-3, min(3, t[3, gy, gx]))),
                             12 * math.exp(max(-3, min(3, t[4, gy, gx]))), sg(t[0, gy, gx])))
    dets.sort(key=lambda d: -d[4])

    def iou(a, b):
        iw = max(0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
        ih = max(0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
        i = iw * ih
        u = a[2] * a[3] + b[2] * b[3] - i
        return i / u if u > 0 else 0
    keep = []
    for d in dets:
        if all(iou(d, k) < nms_iou for k in keep):
            keep.append(d)
    return [(d[0] - d[2] / 2, d[1] - d[3] / 2, d[0] + d[2] / 2, d[1] + d[3] / 2, d[4]) for d in keep[:kmax]]