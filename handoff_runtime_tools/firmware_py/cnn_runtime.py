# cnn_runtime.py - Trinh doc model.bin va chay suy luan CNN (2 backend chung 1 API: CPU & MMIO FPGA).
# Khong dung float; ho tro Conv 3x3/1x1 (SAME/VALID) + ReLU + MaxPool 2x2.
# Ghep voi uart_proto.py va app_*.py khi bien dich bang py2bin.py.
CNN_MAGIC = 0x314E4E43
CNN_HDR_SZ = 32
CNN_DESC_SZ = 52
BACKEND_CPU = 0
BACKEND_FPGA = 1

# Thanh ghi MMIO bo tang toc CNN RTL (theo docs/FPGA_MMIO_SPEC.md)
CNN_BASE = 0xE0000000
CNN_CTRL = CNN_BASE + 0x00
CNN_STATUS = CNN_BASE + 0x04
CNN_SRC_ADDR = CNN_BASE + 0x08
CNN_DST_ADDR = CNN_BASE + 0x0C
CNN_WGT_ADDR = CNN_BASE + 0x10
CNN_BIAS_ADDR = CNN_BASE + 0x14
CNN_MULT_ADDR = CNN_BASE + 0x18
CNN_DIM_IN = CNN_BASE + 0x1C
CNN_CH_CFG = CNN_BASE + 0x20
CNN_OP_CFG = CNN_BASE + 0x24
CNN_CYCLE_CNT = CNN_BASE + 0x28
CNN_VERSION = CNN_BASE + 0x2C

def cnn_valid(model_addr):
    if mem32[model_addr] != CNN_MAGIC:
        return 0
    if mem32[model_addr + 4] != 1:
        return 0
    return 1

def cnn_n_layers(model_addr):
    return mem32[model_addr + 20]

def cnn_in_bytes(model_addr):
    return mem32[model_addr + 8] * mem32[model_addr + 12] * mem32[model_addr + 16]

def cnn_layer_out_bytes(model_addr, layer_idx):
    d = model_addr + CNN_HDR_SZ + layer_idx * CNN_DESC_SZ
    oc = mem32[d + 8]
    h = mem32[d + 12]
    w = mem32[d + 16]
    k = mem32[d + 20]
    pad = mem32[d + 24]
    pool2 = mem32[d + 28]
    ch = h + (pad << 1) - k + 1
    cw = w + (pad << 1) - k + 1
    if pool2 != 0:
        ch = ch >> 1
        cw = cw >> 1
    return oc * ch * cw

def cnn_out_bytes(model_addr):
    n = cnn_n_layers(model_addr)
    if n == 0:
        return 0
    return cnn_layer_out_bytes(model_addr, n - 1)

def cnn_requant(acc, mult, sh, relu):
    if sh == 0:
        q = acc * mult
    else:
        hi = mulh(acc, mult)
        lo = acc * mult
        rnd = 1 << (sh - 1)
        lo2 = lo + rnd
        if lo2 < lo:
            hi = hi + 1
        q = (lo2 >> sh) | (hi << (32 - sh))
    if relu != 0:
        if slt(q, 0):
            q = 0
    else:
        if slt(q, -128):
            q = -128
    if slt(127, q):
        q = 127
    return q

def cnn_run_layer_cpu(desc, model_addr, src, dst):
    ic = mem32[desc + 4]
    oc = mem32[desc + 8]
    h = mem32[desc + 12]
    w = mem32[desc + 16]
    k = mem32[desc + 20]
    pad = mem32[desc + 24]
    pool2 = mem32[desc + 28]
    relu = mem32[desc + 32]
    sh = mem32[desc + 36]
    m_addr = model_addr + mem32[desc + 40]
    w_addr = model_addr + mem32[desc + 44]
    b_addr = model_addr + mem32[desc + 48]

    conv_h = h + (pad << 1) - k + 1
    conv_w = w + (pad << 1) - k + 1
    sub = 1
    if pool2 != 0:
        sub = 2
    out_h = conv_h // sub
    out_w = conv_w // sub
    hw = h * w
    kk = k * k
    w_oc_stride = ic * kk
    h_pad = h + pad
    w_pad = w + pad
    out_idx = 0

    for c_out in range(oc):
        bias_v = mem32[b_addr + (c_out << 2)]
        mult_v = mem32[m_addr + (c_out << 2)]
        w_oc = w_addr + c_out * w_oc_stride
        for py in range(out_h):
            for px in range(out_w):
                best = -128
                for ry in range(sub):
                    oy = py * sub + ry
                    for rx in range(sub):
                        ox = px * sub + rx
                        acc = bias_v
                        for ky in range(k):
                            sy = oy + ky
                            if sy >= pad and sy < h_pad:
                                iy = sy - pad
                                row_in = src + iy * w
                                w_ky = w_oc + ky * k
                                for kx in range(k):
                                    sx = ox + kx
                                    if sx >= pad and sx < w_pad:
                                        ix = sx - pad
                                        in_p = row_in + ix
                                        w_p = w_ky + kx
                                        for c_in in range(ic):
                                            acc += mem8s[in_p] * mem8s[w_p]
                                            in_p += hw
                                            w_p += kk
                        q = cnn_requant(acc, mult_v, sh, relu)
                        if ry == 0 and rx == 0:
                            best = q
                        else:
                            if slt(best, q):
                                best = q
                mem8[dst + out_idx] = best & 0xFF
                out_idx += 1
    return 0

def cnn_fpga_present():
    v = mem32[CNN_VERSION]
    if v == 0 or v == 0xFFFFFFFF:
        return 0
    return 1

def cnn_run_layer_fpga(desc, model_addr, src, dst):
    op_type = mem32[desc]
    ic = mem32[desc + 4]
    oc = mem32[desc + 8]
    h = mem32[desc + 12]
    w = mem32[desc + 16]
    k = mem32[desc + 20]
    pad = mem32[desc + 24]
    pool2 = mem32[desc + 28]
    relu = mem32[desc + 32]
    sh = mem32[desc + 36]
    m_addr = model_addr + mem32[desc + 40]
    w_addr = model_addr + mem32[desc + 44]
    b_addr = model_addr + mem32[desc + 48]

    mem32[CNN_STATUS] = 2
    mem32[CNN_SRC_ADDR] = src
    mem32[CNN_DST_ADDR] = dst
    mem32[CNN_WGT_ADDR] = w_addr
    mem32[CNN_BIAS_ADDR] = b_addr
    mem32[CNN_MULT_ADDR] = m_addr
    mem32[CNN_DIM_IN] = (h << 16) | w
    mem32[CNN_CH_CFG] = (oc << 16) | ic
    mem32[CNN_OP_CFG] = (op_type << 16) | (sh << 10) | (relu << 9) | (pool2 << 8) | (pad << 4) | k
    mem32[CNN_CTRL] = 1

    t0 = ticks_ms()
    while (mem32[CNN_STATUS] & 2) == 0:
        if mem32[CNN_STATUS] & 4:
            return 2
        if ticks_ms() - t0 > 5000:
            return 3
    mem32[CNN_STATUS] = 2
    return 0

def cnn_run_layer(model_addr, layer_idx, src, dst, backend):
    desc = model_addr + CNN_HDR_SZ + layer_idx * CNN_DESC_SZ
    if backend == BACKEND_FPGA:
        return cnn_run_layer_fpga(desc, model_addr, src, dst)
    return cnn_run_layer_cpu(desc, model_addr, src, dst)

def cnn_run(model_addr, in_addr, ping_addr, pong_addr, out_addr, backend):
    if cnn_valid(model_addr) == 0:
        return 1
    n = cnn_n_layers(model_addr)
    if n == 0:
        return 1
    cur_src = in_addr
    for i in range(n):
        if i == n - 1:
            cur_dst = out_addr
        else:
            if (i & 1) == 0:
                cur_dst = ping_addr
            else:
                cur_dst = pong_addr
        rc = cnn_run_layer(model_addr, i, cur_src, cur_dst, backend)
        if rc != 0:
            return rc
        cur_src = cur_dst
    return 0
