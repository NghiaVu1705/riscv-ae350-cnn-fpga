"""export_int8.py - Chuyen doi mo hinh CNN PyTorch (.pt) -> model.bin (int8) + Golden Model + .hex/.mi cho RTL FPGA.

Ho tro:
  1) Nap checkpoint PyTorch (.pt) bat ky dung Conv2d(3x3/1x1) + BatchNorm2d + ReLU + MaxPool2d(2,2)
     (tu dong goi fuse_bn(), luong tu doi xứng int8, kiem tra ngan sach BSRAM/fmap <= 41 KB).
  2) Che do --preset {platenet, ocr, tiny} de kiem thu ngay khi chua co file .pt hoac chua cai torch.

Vi du:
  python export_int8.py --pt ../../Data/Models/platenet_t.pt -o out/platenet.bin
  python export_int8.py --preset platenet -o out/platenet_demo.bin
  python export_int8.py --preset tiny -o out/tiny_demo.bin --rtl-dir out/rtl_vec
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path
import numpy as np

MAGIC = 0x314E4E43  # "CNN1"
VERSION = 1
HDR_FMT = "<8I"     # magic, version, in_w, in_h, in_c, n_layers, out_format, in_mode
DESC_FMT = "<13I"   # op_type, in_c, out_c, h, w, kernel, pad, pool2, relu, shift, mult_off, wgt_off, bias_off
BSRAM_LIMIT = 765 * 1024
FMAP_LIMIT = 41 * 1024


def _align4(n: int) -> int:
    return (n + 3) & ~3


# ------------------------------------------------------------------ Float reference & BN fusion ----
def fuse_conv_bn_np(w, b, mean, var, gamma, beta, eps=1e-5):
    """Gop BatchNorm2d vao Conv2d bang cong thuc tuong duong torch.nn.utils.fusion.fuse_conv_bn_eval."""
    b0 = np.zeros(w.shape[0], dtype=np.float64) if b is None else b.astype(np.float64)
    g = np.ones(w.shape[0], dtype=np.float64) if gamma is None else gamma.astype(np.float64)
    bt = np.zeros(w.shape[0], dtype=np.float64) if beta is None else beta.astype(np.float64)
    scale = g / np.sqrt(var.astype(np.float64) + eps)
    wf = w.astype(np.float64) * scale[:, None, None, None]
    bf = bt + (b0 - mean.astype(np.float64)) * scale
    return wf.astype(np.float32), bf.astype(np.float32)


def conv2d_float_np(x, w, b, pad, relu, pool2):
    """x: [B, C_in, H, W] float32 -> [B, C_out, H_out, W_out] float32."""
    B, C_in, H, W = x.shape
    C_out, _, K, _ = w.shape
    oh = H + 2 * pad - K + 1
    ow = W + 2 * pad - K + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant") if pad > 0 else x
    y = np.zeros((B, C_out, oh, ow), dtype=np.float32)
    for ky in range(K):
        for kx in range(K):
            patch = xp[:, :, ky:ky + oh, kx:kx + ow]
            y += np.einsum("bchw,oc->bohw", patch, w[:, :, ky, kx], optimize=True)
    y += b[None, :, None, None]
    if relu:
        y = np.maximum(y, 0.0)
    if pool2:
        ph, pw = oh // 2, ow // 2
        y = y[:, :, :ph * 2, :pw * 2].reshape(B, C_out, ph, 2, pw, 2).max(axis=(3, 5))
    return y


def run_float_layers(layers, x):
    """Chay lan luot cac tang float da fuse BN; tra (out, ds activation dau ra moi tang)."""
    acts = []
    cur = x.astype(np.float32)
    for lyr in layers:
        cur = conv2d_float_np(cur, lyr["w"], lyr["b"], lyr["pad"], lyr["relu"], lyr["pool2"])
        acts.append(cur)
    return cur, acts


# ------------------------------------------------------------------ Trich xuat tang tu PyTorch / Preset ----
def _make_conv_dict(w, b, pad, relu, pool2):
    return {"w": w.astype(np.float32), "b": b.astype(np.float32),
            "kernel": int(w.shape[2]), "pad": int(pad), "relu": int(relu), "pool2": int(pool2)}


def extract_from_pytorch(pt_path: Path, arch_hint: str = "auto"):
    try:
        import torch
        import torch.nn as nn
    except ImportError as e:
        raise SystemExit("Chua cai PyTorch (`pip install torch`) nen khong nap duoc file .pt. "
                         "Ban co the dung --preset platenet / ocr / tiny de thu ngay.") from e

    # Cho phep import Software/Dataset/models.py neu checkpoint luu nn.Module truc tiep
    ds_dir = Path(__file__).resolve().parents[2] / "Software" / "Dataset"
    if ds_dir.exists() and str(ds_dir) not in sys.path:
        sys.path.insert(0, str(ds_dir))

    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    model = None
    if isinstance(obj, nn.Module):
        model = obj.eval()
    elif isinstance(obj, dict):
        if isinstance(obj.get("model"), nn.Module):
            model = obj["model"].eval()
        else:
            sd = obj.get("state_dict", obj)
            if not isinstance(sd, dict):
                raise SystemExit("Dinh dang file .pt khong hop le")
            # Tu dong nhan dien PlateNetT / PlateOCR_CTC neu can
            if arch_hint == "auto":
                if "head.weight" in sd and "features.0.weight" in sd:
                    arch_hint = "platenet"
                elif any("net.1.running_mean" in k for k in sd):
                    arch_hint = "ocr"
            if arch_hint in ("platenet", "ocr"):
                import models as M
                model = M.PlateNetT() if arch_hint == "platenet" else M.PlateOCR_CTC()
                model.load_state_dict(sd, strict=True)
                model.eval()
            else:
                return _extract_from_state_dict(sd)
    if model is None:
        raise SystemExit("Khong trich xuat duoc mo hinh tu file .pt")

    # Thu thap tuan tu Conv2d, BatchNorm2d, ReLU, MaxPool2d
    seq = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d)):
            seq.append(m)

    layers = []
    i = 0
    while i < len(seq):
        m = seq[i]
        if not isinstance(m, nn.Conv2d):
            raise SystemExit(f"Tang khong ho tro tai vi tri {i}: {type(m).__name__}")
        kh, kw = m.kernel_size
        sh, sw = m.stride
        ph, pw = m.padding
        if kh != kw or sh != 1 or sw != 1 or ph != pw:
            raise SystemExit(f"Chi ho tro Conv kxk stride 1 pad doi xung, gap k={m.kernel_size} s={m.stride} p={m.padding}")
        w = m.weight.detach().cpu().numpy()
        b = np.zeros(w.shape[0], dtype=np.float32) if m.bias is None else m.bias.detach().cpu().numpy()
        i += 1
        if i < len(seq) and isinstance(seq[i], nn.BatchNorm2d):
            bn = seq[i]
            w, b = fuse_conv_bn_np(
                w, b,
                bn.running_mean.detach().cpu().numpy(),
                bn.running_var.detach().cpu().numpy(),
                bn.weight.detach().cpu().numpy() if bn.weight is not None else None,
                bn.bias.detach().cpu().numpy() if bn.bias is not None else None,
                bn.eps,
            )
            i += 1
        relu = 0
        if i < len(seq) and isinstance(seq[i], nn.ReLU):
            relu = 1
            i += 1
        pool2 = 0
        if i < len(seq) and isinstance(seq[i], nn.MaxPool2d):
            if seq[i].kernel_size != 2:
                raise SystemExit(f"Chi ho tro MaxPool2d(2), gap {seq[i].kernel_size}")
            pool2 = 1
            i += 1
        layers.append(_make_conv_dict(w, b, ph, relu, pool2))

    # Doan thong so dau vao/ra
    in_c = layers[0]["w"].shape[1]
    if len(layers) == 5 and layers[-1]["w"].shape[0] == 5:
        return layers, (160, 128, in_c), 1, 1  # out_format=1 (Det), in_mode=1 (U7)
    if len(layers) == 7 and layers[-1]["w"].shape[0] == 64:
        return layers, (160, 48, in_c), 2, 0   # out_format=2 (OCR), in_mode=0 (zero-centered)
    return layers, (160, 128, in_c), 0, 0


def _extract_from_state_dict(sd: dict):
    """Fallback khi chi co state_dict thuan (Conv2d + tuy chon BatchNorm2d theo thu tu khoa)."""
    keys = list(sd.keys())
    conv_prefixes = [k[:-7] for k in keys if k.endswith(".weight") and sd[k].ndim == 4]
    layers = []
    for idx, p in enumerate(conv_prefixes):
        w = sd[p + ".weight"].detach().cpu().numpy()
        b = sd[p + ".bias"].detach().cpu().numpy() if (p + ".bias") in sd else np.zeros(w.shape[0], np.float32)
        is_last = (idx == len(conv_prefixes) - 1)
        layers.append(_make_conv_dict(w, b, pad=1, relu=0 if is_last else 1, pool2=0))
    return layers, (160, 128, layers[0]["w"].shape[1]), 0, 0


def build_preset(name: str, seed: int = 42):
    """Tao mo hinh mau (tinh toan duoc bang numpy thuan, khong can torch) de kiem thu som Moc 3."""
    rng = np.random.default_rng(seed)

    def rand_conv(ic, oc, k, pad, relu, pool2, with_bn=False):
        scale = math.sqrt(2.0 / (ic * k * k))
        w = rng.normal(0.0, scale, (oc, ic, k, k)).astype(np.float32)
        b = rng.normal(0.0, 0.05, oc).astype(np.float32)
        if with_bn:
            mean = rng.normal(0.0, 0.2, oc).astype(np.float32)
            var = rng.uniform(0.5, 1.5, oc).astype(np.float32)
            gamma = rng.uniform(0.7, 1.3, oc).astype(np.float32)
            beta = rng.normal(0.0, 0.05, oc).astype(np.float32)
            w, b = fuse_conv_bn_np(w, b, mean, var, gamma, beta)
        return _make_conv_dict(w, b, pad, relu, pool2)

    if name == "platenet":
        layers = [
            rand_conv(1, 8, 3, 1, 1, 1, True),
            rand_conv(8, 16, 3, 1, 1, 1, True),
            rand_conv(16, 32, 3, 1, 1, 1, True),
            rand_conv(32, 32, 3, 1, 1, 1, True),
            rand_conv(32, 5, 3, 1, 0, 0, False),
        ]
        return layers, (160, 128, 1), 1, 1
    if name == "ocr":
        layers = [
            rand_conv(1, 16, 3, 1, 1, 1, True),
            rand_conv(16, 32, 3, 1, 1, 1, True),
            rand_conv(32, 64, 3, 0, 1, 0, True),
            rand_conv(64, 64, 3, 0, 1, 0, True),
            rand_conv(64, 64, 3, 0, 1, 0, True),
            rand_conv(64, 64, 3, 0, 1, 0, True),
            rand_conv(64, 64, 3, 0, 0, 0, False),
        ]
        return layers, (160, 48, 1), 2, 0
    if name == "tiny":
        layers = [
            rand_conv(1, 4, 3, 1, 1, 1, True),
            rand_conv(4, 8, 3, 1, 1, 1, True),
            rand_conv(8, 5, 3, 1, 0, 0, False),
        ]
        return layers, (32, 24, 1), 0, 0
    raise SystemExit(f"Preset khong ho tro: {name}")


# ------------------------------------------------------------------ Luong tu int8 & Dong goi model.bin ----
def quantize_and_pack(layers, in_shape, out_format: int, in_mode: int, calib_x: np.ndarray):
    in_w, in_h, in_c = in_shape
    _, acts_f = run_float_layers(layers, calib_x)

    s_in = 1.0 / 127.0
    cur_h, cur_w, cur_c = in_h, in_w, in_c
    packed_layers = []
    out_scales = []
    peak_fmap = in_c * in_h * in_w

    for idx, (lyr, act) in enumerate(zip(layers, acts_f)):
        wf, bf = lyr["w"], lyr["b"]
        oc, ic, k, _ = wf.shape
        assert ic == cur_c
        pad, relu, pool2 = lyr["pad"], lyr["relu"], lyr["pool2"]

        absmax = float(np.max(np.abs(act)))
        s_out = max(absmax, 1e-6) / 127.0
        out_scales.append(s_out)

        w_max = np.max(np.abs(wf), axis=(1, 2, 3))
        s_w = np.maximum(w_max, 1e-8) / 127.0
        w_q = np.clip(np.round(wf / s_w[:, None, None, None]), -127, 127).astype(np.int8)
        b_q = np.round(bf / (s_in * s_w)).astype(np.int64)
        if np.any(b_q < -(1 << 31)) or np.any(b_q >= (1 << 31)):
            raise SystemExit(f"Bias tang {idx} vuot pham vi int32")
        b_q = b_q.astype(np.int32)

        real_m = (s_in * s_w) / s_out
        m_max = float(np.max(real_m))
        # Chon shift trong [1, 30] sao cho M_max * 2^shift <= 2^28 (khong tran int32)
        shift = 30
        while shift > 1 and m_max * (1 << shift) > (1 << 28):
            shift -= 1
        m_q = np.round(real_m * (1 << shift)).astype(np.int64)
        m_q = np.clip(m_q, 1, (1 << 30) - 1).astype(np.int32)

        conv_h = cur_h + 2 * pad - k + 1
        conv_w = cur_w + 2 * pad - k + 1
        out_h = conv_h // 2 if pool2 else conv_h
        out_w = conv_w // 2 if pool2 else conv_w
        out_bytes = oc * out_h * out_w
        peak_fmap = max(peak_fmap, out_bytes)

        packed_layers.append({
            "op_type": 0, "in_c": ic, "out_c": oc, "h": cur_h, "w": cur_w,
            "kernel": k, "pad": pad, "pool2": pool2, "relu": relu, "shift": shift,
            "out_h": out_h, "out_w": out_w, "out_bytes": out_bytes,
            "s_in": s_in, "s_out": s_out,
            "m": m_q, "wgt": w_q, "b": b_q,
        })
        cur_h, cur_w, cur_c = out_h, out_w, oc
        s_in = s_out

    # Dong goi model.bin
    n_layers = len(packed_layers)
    data_start = struct.calcsize(HDR_FMT) + n_layers * struct.calcsize(DESC_FMT)
    blobs = bytearray()
    descs = []
    for p in packed_layers:
        mult_off = data_start + len(blobs)
        blobs.extend(p["m"].astype("<i4").tobytes())
        wgt_off = data_start + len(blobs)
        wb = p["wgt"].astype(np.int8).tobytes()
        blobs.extend(wb)
        pad_len = _align4(len(wb)) - len(wb)
        if pad_len:
            blobs.extend(b"\x00" * pad_len)
        bias_off = data_start + len(blobs)
        blobs.extend(p["b"].astype("<i4").tobytes())
        descs.append(struct.pack(
            DESC_FMT,
            p["op_type"], p["in_c"], p["out_c"], p["h"], p["w"],
            p["kernel"], p["pad"], p["pool2"], p["relu"], p["shift"],
            mult_off, wgt_off, bias_off,
        ))

    hdr = struct.pack(HDR_FMT, MAGIC, VERSION, in_w, in_h, in_c, n_layers, out_format, in_mode)
    model_bytes = hdr + b"".join(descs) + bytes(blobs)

    stats = {
        "in_shape": [in_c, in_h, in_w],
        "out_shape": [cur_c, cur_h, cur_w],
        "n_layers": n_layers,
        "out_format": out_format,
        "in_mode": in_mode,
        "model_bytes": len(model_bytes),
        "weights_bytes": sum(p["wgt"].size for p in packed_layers),
        "peak_fmap_bytes": peak_fmap,
        "max_input_width": max(p["w"] for p in packed_layers),
        "out_scale": out_scales[-1],
        "layers": [
            {
                "in": [p["in_c"], p["h"], p["w"]],
                "out": [p["out_c"], p["out_h"], p["out_w"]],
                "k": p["kernel"], "pad": p["pad"], "pool2": p["pool2"], "relu": p["relu"],
                "shift": p["shift"], "wgt_bytes": p["wgt"].size, "out_bytes": p["out_bytes"],
                "s_out": p["s_out"],
            }
            for p in packed_layers
        ],
    }
    return model_bytes, stats


# ------------------------------------------------------------------ Golden Model so nguyen (doc tu model.bin) ----
def parse_model_bin(model_bytes: bytes):
    hdr_sz = struct.calcsize(HDR_FMT)
    desc_sz = struct.calcsize(DESC_FMT)
    magic, ver, in_w, in_h, in_c, n_layers, out_fmt, in_mode = struct.unpack_from(HDR_FMT, model_bytes, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"Header model.bin khong hop le: magic={magic:#x} ver={ver}")
    layers = []
    for i in range(n_layers):
        vals = struct.unpack_from(DESC_FMT, model_bytes, hdr_sz + i * desc_sz)
        op, ic, oc, h, w, k, pad, pool2, relu, sh, m_off, w_off, b_off = vals
        m = np.frombuffer(model_bytes, "<i4", oc, m_off).copy()
        w_arr = np.frombuffer(model_bytes, np.int8, oc * ic * k * k, w_off).reshape(oc, ic, k, k).copy()
        b = np.frombuffer(model_bytes, "<i4", oc, b_off).copy()
        layers.append({
            "op_type": op, "in_c": ic, "out_c": oc, "h": h, "w": w,
            "kernel": k, "pad": pad, "pool2": pool2, "relu": relu, "shift": sh,
            "m": m, "wgt": w_arr, "b": b,
        })
    return {"in_w": in_w, "in_h": in_h, "in_c": in_c, "out_format": out_fmt, "in_mode": in_mode, "layers": layers}


def golden_run_layer(lyr: dict, x_i8: np.ndarray) -> np.ndarray:
    """Chay 1 tang bang so nguyen chinh xac tung bit theo MODEL_FORMAT.md. x_i8: [in_c, h, w] int8."""
    ic, h, w = lyr["in_c"], lyr["h"], lyr["w"]
    oc, k, pad, pool2, relu, sh = lyr["out_c"], lyr["kernel"], lyr["pad"], lyr["pool2"], lyr["relu"], lyr["shift"]
    assert x_i8.shape == (ic, h, w) and x_i8.dtype == np.int8
    conv_h = h + 2 * pad - k + 1
    conv_w = w + 2 * pad - k + 1
    xp = np.pad(x_i8, ((0, 0), (pad, pad), (pad, pad)), mode="constant").astype(np.int32) if pad > 0 else x_i8.astype(np.int32)
    w32 = lyr["wgt"].astype(np.int32)
    b64 = lyr["b"].astype(np.int64)
    m64 = lyr["m"].astype(np.int64)

    acc = np.broadcast_to(b64[:, None, None], (oc, conv_h, conv_w)).copy()
    for ky in range(k):
        for kx in range(k):
            patch = xp[:, ky:ky + conv_h, kx:kx + conv_w]
            acc += np.einsum("chw,oc->ohw", patch, w32[:, :, ky, kx], optimize=True).astype(np.int64)

    rnd = np.int64(1 << (sh - 1)) if sh > 0 else np.int64(0)
    q = (acc * m64[:, None, None] + rnd) >> sh
    lo = 0 if relu else -128
    q = np.clip(q, lo, 127).astype(np.int8)
    if pool2:
        ph, pw = conv_h // 2, conv_w // 2
        q = q[:, :ph * 2, :pw * 2].reshape(oc, ph, 2, pw, 2).max(axis=(2, 4))
    return q


def golden_run_model(model_bytes: bytes, x_i8: np.ndarray):
    meta = parse_model_bin(model_bytes)
    cur = x_i8.astype(np.int8)
    outs = []
    for lyr in meta["layers"]:
        cur = golden_run_layer(lyr, cur)
        outs.append(cur)
    return cur, outs


# ------------------------------------------------------------------ Xuat .hex / .mi cho RTL FPGA ----
def write_rtl_vectors(rtl_dir: Path, model_bytes: bytes, x_i8: np.ndarray, y_i8: np.ndarray):
    rtl_dir.mkdir(parents=True, exist_ok=True)
    # 1) model_bytes.hex (moi byte 1 dong) va model_words.mi (Gowin Memory Initialization 32-bit)
    (rtl_dir / "model_bytes.hex").write_text("\n".join(f"{b:02X}" for b in model_bytes) + "\n", encoding="ascii")
    padded = model_bytes + b"\x00" * ((4 - len(model_bytes) % 4) % 4)
    words = [int.from_bytes(padded[i:i + 4], "little") for i in range(0, len(padded), 4)]
    mi = [
        "#File_format=Hex",
        "#Address_depth=" + str(len(words)),
        "#Data_width=32",
        *[f"{w:08X}" for w in words],
    ]
    (rtl_dir / "model_words.mi").write_text("\n".join(mi) + "\n", encoding="ascii")
    # 2) test vector input/output int8 cho RTL testbench
    (rtl_dir / "input_i8.hex").write_text("\n".join(f"{int(b) & 0xFF:02X}" for b in x_i8.ravel()) + "\n", encoding="ascii")
    (rtl_dir / "golden_out_i8.hex").write_text("\n".join(f"{int(b) & 0xFF:02X}" for b in y_i8.ravel()) + "\n", encoding="ascii")


def load_calib_u8(calib_path: Path, in_w: int, in_h: int, in_c: int, max_n: int, rng: np.random.Generator) -> np.ndarray:
    """Nap du lieu hieu chuan uint8 [N, C, H, W] tu .npz/.npy, thu muc anh, hoac file .txt (train/val)."""
    if in_c != 1:
        raise SystemExit(f"Hien tai --calib chi ho tro anh xam 1 kenh (in_c={in_c})")
    p = calib_path
    if not p.exists():
        raise SystemExit(f"Khong thay duong dan hieu chuan: {p}")

    arr = None
    if p.is_file() and p.suffix.lower() in (".npy", ".npz"):
        if p.suffix.lower() == ".npy":
            arr = np.load(p)
        else:
            z = np.load(p)
            key = "x" if "x" in z else ("images" if "images" in z else z.files[0])
            arr = z[key]
        if arr.ndim == 4 and arr.shape[1] == in_c:
            pass
        elif arr.ndim == 3:
            arr = arr[:, None, :, :]
        elif arr.ndim == 4 and arr.shape[-1] == in_c:
            arr = np.transpose(arr, (0, 3, 1, 2))
        else:
            raise SystemExit(f"Kich thuoc mang hieu chuan khong hop le: {arr.shape}")
        if len(arr) > max_n:
            idx = rng.choice(len(arr), size=max_n, replace=False)
            arr = arr[idx]
        if arr.shape[2] != in_h or arr.shape[3] != in_w:
            if str(Path(__file__).resolve().parent) not in sys.path:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
            import ref_ops as R
            resized = [R.resize_area(arr[i, 0].astype(np.uint8), in_w, in_h, 2) for i in range(len(arr))]
            arr = np.stack(resized)[:, None, :, :]
        return np.clip(arr, 0, 255).astype(np.uint8)

    # Thu muc anh hoac danh sach .txt (vd train.txt / val.txt)
    if p.is_file() and p.suffix.lower() == ".txt":
        base = p.parent
        img_paths = [base / ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    elif p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".pgm"}
        img_paths = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts)
    else:
        raise SystemExit(f"Dinh dang --calib khong ho tro: {p}")

    if not img_paths:
        raise SystemExit(f"Khong tim thay anh nao trong {p}")
    if len(img_paths) > max_n:
        sel = sorted(rng.choice(len(img_paths), size=max_n, replace=False))
        img_paths = [img_paths[i] for i in sel]

    try:
        import cv2
    except ImportError:
        cv2 = None
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if cv2 is None and Image is None:
        raise SystemExit("Can cai `opencv-python` hoac `pillow` de doc file anh cho --calib (hoac dung file .npz/.npy)")

    import ref_ops as R
    xs = []
    for ip in img_paths:
        if cv2 is not None:
            g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
        else:
            g = np.asarray(Image.open(ip).convert("L"), dtype=np.uint8)
        if g.shape != (in_h, in_w):
            g = R.resize_area(g, in_w, in_h, 2)
        xs.append(g)
    if not xs:
        raise SystemExit(f"Khong doc duoc anh hop le nao tu {p}")
    return np.stack(xs)[:, None, :, :].astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export PyTorch .pt (hoac --preset) sang model.bin int8 + Golden Model + .hex/.mi")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pt", help="Duong dan file checkpoint PyTorch (.pt)")
    g.add_argument("--preset", choices=["platenet", "ocr", "tiny"], help="Tao model mau khi chua co file .pt")
    ap.add_argument("--arch", choices=["auto", "platenet", "ocr"], default="auto")
    ap.add_argument("--out-format", choices=["auto", "raw", "det", "ocr"], default="auto",
                    help="Dinh dang tensor ra (khong can doan theo so tang)")
    ap.add_argument("--in-mode", choices=["auto", "zero", "u7"], default="auto",
                    help="Quy uoc dau vao: zero = x/127.5-1 (int8), u7 = x/255 [0..127]")
    ap.add_argument("--in-w", type=int, default=None, help="Ghi de chieu rong dau vao")
    ap.add_argument("--in-h", type=int, default=None, help="Ghi de chieu cao dau vao")
    ap.add_argument("--calib", default=None,
                    help="Duong dan du lieu hieu chuan (.npz/.npy/thu muc anh/.txt; CHI dung tap train/val, KHONG dung test)")
    ap.add_argument("-o", "--out", required=True, help="Duong dan file model.bin dau ra")
    ap.add_argument("--rtl-dir", default=None, help="Thu muc xuat file .hex/.mi cho mo phong RTL FPGA")
    ap.add_argument("--calib-n", type=int, default=None, help="So mau hieu chuan scale (mac dinh 32 neu co --calib, 8 neu ngau nhien)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    if a.pt:
        layers, in_shape, out_fmt, in_mode = extract_from_pytorch(Path(a.pt), a.arch)
    else:
        layers, in_shape, out_fmt, in_mode = build_preset(a.preset, a.seed)

    fmt_map = {"raw": 0, "det": 1, "ocr": 2}
    mode_map = {"zero": 0, "u7": 1}
    if a.out_format != "auto":
        out_fmt = fmt_map[a.out_format]
    if a.in_mode != "auto":
        in_mode = mode_map[a.in_mode]
    in_w, in_h, in_c = in_shape
    if a.in_w is not None:
        in_w = a.in_w
    if a.in_h is not None:
        in_h = a.in_h
    in_shape = (in_w, in_h, in_c)

    calib_n = a.calib_n if a.calib_n is not None else (32 if a.calib else 8)
    rng = np.random.default_rng(a.seed)
    if a.calib:
        x_u8 = load_calib_u8(Path(a.calib), in_w, in_h, in_c, calib_n, rng)
    else:
        if a.pt:
            print("[CANH BAO] Dang hieu chuan thang luong tu bang nhieu ngau nhien cho file .pt that — "
                  "nen truyen --calib <tap train/val> de giu do chinh xac int8!", file=sys.stderr)
        x_u8 = rng.integers(0, 256, (calib_n, in_c, in_h, in_w), dtype=np.uint8)

    if in_mode == 1:
        x_i8 = ((x_u8.astype(np.int32) * 127 + 127) // 255).astype(np.int8)
        x_flt = x_u8.astype(np.float32) / 255.0
    else:
        x_i8 = (x_u8.astype(np.int32) - 128).astype(np.int8)
        x_flt = x_i8.astype(np.float32) / 127.0

    model_bytes, stats = quantize_and_pack(layers, in_shape, out_fmt, in_mode, x_flt)

    # Kiem tra Golden Model so voi float32
    y_flt, _ = run_float_layers(layers, x_flt[:1])
    y_gld, _ = golden_run_model(model_bytes, x_i8[0])
    y_deq = y_gld.astype(np.float32) * stats["out_scale"]
    diff = np.abs(y_flt[0] - y_deq)
    mae = float(diff.mean())
    max_e = float(diff.max())

    # Kiem tra ngan sach FPGA
    w_ok = stats["weights_bytes"] <= BSRAM_LIMIT
    f_ok = stats["peak_fmap_bytes"] <= FMAP_LIMIT
    w_dim_ok = all(l["in"][2] <= 160 for l in stats["layers"])

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(model_bytes)
    stats["float_vs_int8"] = {"mae": mae, "max_abs_err": max_e}
    stats["budget_ok"] = bool(w_ok and f_ok and w_dim_ok)
    out_path.with_suffix(".meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if a.rtl_dir:
        write_rtl_vectors(Path(a.rtl_dir), model_bytes, x_i8[0], y_gld)

    print(f"[EXPORT] {out_path} ({len(model_bytes)} B), {stats['n_layers']} tang, "
          f"in={stats['in_shape']} -> out={stats['out_shape']}")
    print(f"[NGAN SACH] weights={stats['weights_bytes']/1024:.1f} KB (<=765 KB: {'OK' if w_ok else 'VUOT'}), "
          f"peak_fmap={stats['peak_fmap_bytes']/1024:.1f} KB (<=41 KB: {'OK' if f_ok else 'VUOT'}), "
          f"W<=160: {'OK' if w_dim_ok else 'VUOT'}")
    print(f"[GOLDEN] float32 vs int8: MAE={mae:.5f}, max_err={max_e:.5f} (out_scale={stats['out_scale']:.6f})")
    return 0 if stats["budget_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
