# img_ops.py - tien xu ly anh bang so nguyen (khong float) cho AE350.
# mode dau ra: 0 = pixel XOR 128 (zero-centered, OCR) | 1 = (pixel*127+127)//255 (U7, PlateNet-T x/255) | 2 = giu nguyen
FRAME_W = 320
FRAME_H = 240
DET_W = 160
DET_H = 128
OCR_W = 160
OCR_H = 48
DET_IN = 0x00120000
OCR_IN = 0x00128000
COLI = 0x00151000
COLF = 0x00151200
TMPB = 0x00180000

def rgb565_to_gray(src, dst, w, h):
    n = w * h
    for i in range(n):
        p = mem16[src + (i << 1)]
        r = (p >> 11) & 31
        g = (p >> 5) & 63
        b = p & 31
        r = (r << 3) | (r >> 2)
        g = (g << 2) | (g >> 4)
        b = (b << 3) | (b >> 2)
        mem8[dst + i] = (77 * r + 150 * g + 29 * b + 128) >> 8

def resize_area(src, stride, sw, sh, dst, dw, dh, mode):
    for y in range(sh):
        row = src + y * stride
        for dx in range(dw):
            a = dx * sw
            b = a + sw
            j = a // dw
            acc = 0
            while j * dw < b:
                lo = j * dw
                if lo < a:
                    lo = a
                hi = (j + 1) * dw
                if hi > b:
                    hi = b
                acc += (hi - lo) * mem8[row + j]
                j += 1
            mem32[TMPB + ((y * dw + dx) << 2)] = acc
    den = sw * sh
    half = den >> 1
    for dy in range(dh):
        a = dy * sh
        b = a + sh
        j0 = a // dh
        o = dst + dy * dw
        for dx in range(dw):
            j = j0
            acc = 0
            while j * dh < b:
                lo = j * dh
                if lo < a:
                    lo = a
                hi = (j + 1) * dh
                if hi > b:
                    hi = b
                acc += (hi - lo) * mem32[TMPB + ((j * dw + dx) << 2)]
                j += 1
            v = (acc + half) // den
            if mode == 0:
                v = v ^ 128
            if mode == 1:
                v = (v * 127 + 127) // 255
            mem8[o + dx] = v

def resize_bilinear(src, stride, sw, sh, dst, dw, dh, mode):
    for dx in range(dw):
        num = ((2 * dx + 1) * sw * 32768) // dw
        fx = 0
        if num >= 32768:
            fx = num - 32768
        mem16[COLI + (dx << 1)] = fx >> 16
        mem16[COLF + (dx << 1)] = (fx >> 8) & 255
    for dy in range(dh):
        num = ((2 * dy + 1) * sh * 32768) // dh
        fy = 0
        if num >= 32768:
            fy = num - 32768
        yi = fy >> 16
        wy = (fy >> 8) & 255
        y1 = yi + 1
        if y1 >= sh:
            y1 = sh - 1
        r0 = src + yi * stride
        r1 = src + y1 * stride
        o = dst + dy * dw
        for dx in range(dw):
            xi = mem16[COLI + (dx << 1)]
            wx = mem16[COLF + (dx << 1)]
            x1 = xi + 1
            if x1 >= sw:
                x1 = sw - 1
            top = mem8[r0 + xi] * (256 - wx) + mem8[r0 + x1] * wx
            bot = mem8[r1 + xi] * (256 - wx) + mem8[r1 + x1] * wx
            v = (top * (256 - wy) + bot * wy + 32768) >> 16
            if mode == 0:
                v = v ^ 128
            if mode == 1:
                v = (v * 127 + 127) // 255
            mem8[o + dx] = v

def crop_and_resize_ocr(src, x0, y0, x1, y1, pad, dst):
    if x1 > FRAME_W:
        x1 = FRAME_W
    if y1 > FRAME_H:
        y1 = FRAME_H
    if x1 <= x0:
        return 0
    if y1 <= y0:
        return 0
    padx = ((x1 - x0) * pad) // 100
    pady = ((y1 - y0) * pad) // 100
    nx0 = 0
    if x0 > padx:
        nx0 = x0 - padx
    ny0 = 0
    if y0 > pady:
        ny0 = y0 - pady
    nx1 = x1 + padx
    if nx1 > FRAME_W:
        nx1 = FRAME_W
    ny1 = y1 + pady
    if ny1 > FRAME_H:
        ny1 = FRAME_H
    sw = nx1 - nx0
    sh = ny1 - ny0
    p = src + ny0 * FRAME_W + nx0
    if sw > OCR_W:
        resize_area(p, FRAME_W, sw, sh, dst, OCR_W, OCR_H, 0)
    else:
        resize_bilinear(p, FRAME_W, sw, sh, dst, OCR_W, OCR_H, 0)
    return 1