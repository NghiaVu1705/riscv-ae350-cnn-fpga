"""MicroPython @micropython.viper preprocessing, 6-row vertical half-pool & CTC decoders for AE350.

Matches PlateOCRFPGANetV5 (V5HiRes12: 12 plain Conv3x3 SAME layers after RepVGG folding,
243.0 KB w+b <= 250 KB, 30.0 KB peak fmap <= 41 KB, output [64, 12, 40] int8 -> [80, 32] int16).
"""

ALPHABET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"


@micropython.viper
def preprocess_plate_p2_p98_viper(in_u8: ptr8, out_i8: ptr8, hist: ptr16, lut: ptr8):
    """Per-image p2..p98 linear contrast stretch (uint8[7680] -> signed int8 stored as uint8[7680])."""
    for i in range(256):
        hist[i] = 0
    for i in range(7680):
        v: int = int(in_u8[i])
        hist[v] = int(hist[v]) + 1

    cdf: int = 0
    lo: int = 0
    hi: int = 255
    got_lo: int = 0
    for v in range(256):
        cdf += int(hist[v])
        if got_lo == 0 and cdf > 154:
            lo = v
            got_lo = 1
        if cdf > 7526:
            hi = v
            break

    span: int = hi - lo
    if span < 64:
        span = 64
    mid2: int = lo + hi
    half_span: int = span >> 1

    for v in range(256):
        num: int = (2 * v - mid2) * 127
        q: int = ((num + half_span) // span) if num >= 0 else -((-num + half_span) // span)
        if q > 127:
            q = 127
        if q < -127:
            q = -127
        lut[v] = q & 0xFF

    for i in range(7680):
        out_i8[i] = lut[in_u8[i]]


@micropython.viper
def split_head_v5_6row_viper(conv9_chw: ptr8, logits_i16: ptr16):
    """6-row zero-dead-zone vertical half-pool from Conv9 [64, 12, 40] int8 -> [80, 32] int16."""
    for x in range(40):
        dst0: int = x * 32
        dst1: int = (40 + x) * 32
        for c in range(32):
            base0: int = c * 480 + x
            base1: int = (32 + c) * 480 + 240 + x
            s0: int = 0
            s1: int = 0
            for y in range(6):
                v0: int = int(conv9_chw[base0 + y * 40])
                if v0 >= 128:
                    v0 -= 256
                v1: int = int(conv9_chw[base1 + y * 40])
                if v1 >= 128:
                    v1 -= 256
                s0 += v0
                s1 += v1
            logits_i16[dst0 + c] = s0
            logits_i16[dst1 + c] = s1


@micropython.viper
def _argmax_i16(buf: ptr16, offset: int, start: int, end: int) -> int:
    best_idx: int = start
    v0: int = int(buf[offset + start])
    if v0 >= 32768:
        v0 -= 65536
    best_val: int = v0
    for c in range(start + 1, end):
        v: int = int(buf[offset + c])
        if v >= 32768:
            v -= 65536
        if v > best_val:
            best_val = v
            best_idx = c
    return best_idx


@micropython.viper
def ctc_decode_vn_plate_viper(logits_i16: ptr16, out_idx: ptr8, peaks: ptr8, vn_syntax: int) -> int:
    """Decode [80, 32] int16 logits into out_idx[0..len-1]. Set vn_syntax=0 for raw greedy."""
    prev: int = 31
    out_len: int = 0
    cur_t: int = -1
    cur_val: int = -32768

    for t in range(80):
        off: int = t * 32
        idx: int = _argmax_i16(logits_i16, off, 0, 32)
        v: int = int(logits_i16[off + idx])
        if v >= 32768:
            v -= 65536
        if idx != 31:
            if idx == prev:
                if v > cur_val:
                    cur_val = v
                    cur_t = t
            else:
                if cur_t >= 0 and out_len > 0:
                    peaks[out_len - 1] = cur_t
                if out_len < 15:
                    out_idx[out_len] = idx
                    peaks[out_len] = t
                    out_len += 1
                cur_t = t
                cur_val = v
        prev = idx

    if cur_t >= 0 and out_len > 0:
        peaks[out_len - 1] = cur_t

    if vn_syntax != 0:
        digits: int = 0
        for i in range(out_len):
            if int(out_idx[i]) < 10:
                digits += 1
        if (out_len == 8 and digits >= 5) or (out_len == 7 and int(out_idx[0]) < 10 and int(out_idx[1]) < 10):
            for pos in range(2):
                if int(out_idx[pos]) >= 10:
                    out_idx[pos] = _argmax_i16(logits_i16, int(peaks[pos]) * 32, 0, 10)
            if int(out_idx[2]) < 10:
                out_idx[2] = _argmax_i16(logits_i16, int(peaks[2]) * 32, 10, 31)
            for pos in range(3, out_len):
                if int(out_idx[pos]) >= 10:
                    out_idx[pos] = _argmax_i16(logits_i16, int(peaks[pos]) * 32, 0, 10)

    return out_len
