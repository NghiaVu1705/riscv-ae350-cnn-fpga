# post_ops.py - hau xu ly: post_ocr (giai ma CTC greedy, Mo hinh 2 PlateOCR_CTC).
# Dau vao: logits int8 co dau, CHW lien tuc [64][2][30]: dia chi = src + c*60 + y*30 + x
#   30 buoc dau  = hang tren (y=0), kenh 0..31;  30 buoc sau = hang duoi (y=1), kenh 32..63.
# Bang "0123456789ABCDEFGHKLMNPRSTUVXYZ" (31 lop 0..30), blank = 31.
# Dau ra: chuoi ASCII ket thuc 0 tai dst, tra ve so ky tu.
def ocr_char(idx):
    if idx < 10:
        return 48 + idx
    j = idx - 10
    if j < 8:
        return 65 + j
    if j < 12:
        return 67 + j
    if j == 12:
        return 68 + j
    if j < 18:
        return 69 + j
    return 70 + j

def post_ocr(src, dst):
    n = 0
    prev = 99
    for t in range(60):
        base = src + t
        if t >= 30:
            base = base + 1920
        best = 0
        bv = mem8s[base]
        for c in range(1, 32):
            v = mem8s[base + c * 60]
            if slt(bv, v):
                bv = v
                best = c
        if best != prev:
            if best < 31:
                mem8[dst + n] = ocr_char(best)
                n += 1
        prev = best
    mem8[dst + n] = 0
    return n