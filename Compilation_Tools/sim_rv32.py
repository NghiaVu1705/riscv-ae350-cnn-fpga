#!/usr/bin/env python3
"""
sim_rv32.py — Trình mô phỏng CPU RISC-V RV32IM + ngoại vi AE350 SoC cho kiểm thử
chạy thật file nhị phân .bin biên dịch bởi py2bin.py (hoặc riscv64-elf-gcc).

Mô phỏng chính xác bản đồ bộ nhớ AE350 (docs/MEMORY_MAP.md):
  - 0x0000_0000 : DDR3 (2 MB mô phỏng)
  - 0x4000_0000 : Khối tăng tốc FPGA CNN 16x9 PE (MMIO + Desc/Ping/Pong/Weight BSRAM,
                  tính toán bit-exact khớp 100% Verilog RTL lpr_cnn_core.v)
  - 0x8000_0000 : SPI Flash XIP (nạp file .bin)
  - 0xA020_0000 : DLM 64 KB (stack + data)
  - 0xF030_0000 : UART2 (ATCUART100 kết nối hàng đợi RX/TX nhị phân)
  - 0xF070_0000 : GPIO LED[3:0]
"""
from __future__ import annotations

import struct
import sys
from collections import deque
from pathlib import Path
from typing import Deque, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "Software" / "Dataset"
if str(DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(DATASET_DIR))

import export_int8 as E  # noqa: E402


def s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def u32(v: int) -> int:
    return v & 0xFFFFFFFF


def sext(v: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (v & (sign - 1)) - (v & sign)


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= (b & 0xFF) << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else ((crc << 1) & 0xFFFF)
    return crc


def pack_proto(cmd: int, payload: bytes = b"") -> bytes:
    hdr = struct.pack("<BI", cmd, len(payload))
    crc = crc16_ccitt(hdr + payload)
    return b"\xAA\x55" + hdr + payload + struct.pack("<H", crc)


def unpack_proto(buf: bytearray) -> Tuple[int, bytes]:
    idx = buf.find(b"\xAA\x55")
    if idx < 0:
        raise RuntimeError(f"Khong tim thay header 0xAA 0x55 trong TX ({len(buf)} B)")
    if idx > 0:
        del buf[:idx]
    cmd, length = struct.unpack_from("<BI", buf, 2)
    end = 7 + length + 2
    if len(buf) < end:
        raise RuntimeError(f"Goi phan hoi chua du byte ({len(buf)} < {end})")
    payload = bytes(buf[7:7 + length])
    rx_crc, = struct.unpack_from("<H", buf, 7 + length)
    exp_crc = crc16_ccitt(bytes(buf[2:7 + length]))
    del buf[:end]
    if rx_crc != exp_crc:
        raise RuntimeError(f"Loi CRC16 phan hoi: rx=0x{rx_crc:04x} != exp=0x{exp_crc:04x}")
    return cmd, payload


class AE350Simulator:
    """Bộ mô phỏng AE350 RV32IM + FPGA CNN Accelerator (bit-exact)."""

    def __init__(self, bin_path: Path, skip_c_startup: bool = True, *, native_video: bool = True) -> None:
        self.flash = bytearray(bin_path.read_bytes())
        while len(self.flash) % 4 != 0:
            self.flash.append(0)
        self.ddr = bytearray(2 * 1024 * 1024)       # 2 MB DDR3
        self.dlm = bytearray(64 * 1024)             # 64 KB DLM

        # FPGA CNN Accelerator BSRAMs (khớp lpr_cnn_accel_top.v)
        self.desc_ram = bytearray(1024)             # 0x4001_0000
        self.ping_ram = bytearray(65536)            # 0x4002_0000
        self.pong_ram = bytearray(65536)            # 0x4003_0000
        self.weight_ram = bytearray(262144)         # 0x4004_0000

        # Video Camera OV5640 + Dual-HDMI OSD (0x4008_0000..0x400A_00FF) & Flash @ 0x8010_0000
        self.flash_lprw = bytearray(b"\xff" * 262144)
        self.vid_fb = bytearray(76800)              # 0x4008_0000 (320x240)
        self.vid_ctrl = 0x04                        # osd_en=1
        self.vid_cam_active = 0
        self.vid_frame_cnt = 0
        self.native_video = native_video
        self.sharp_profile = 2
        self.hd_requested = False
        self.hd_latest = None
        self.hd_pinned = None
        self.hd_seq = 0
        self.hd_pin_seq = 0
        self.hd_reads = 0
        self.vid_osd_nbox = 0
        self.vid_osd_stats = 0
        self.vid_osd_regs = bytearray(256)
        self.vid_osd_staging = bytearray(256)

        self.cnn_status = 0xA3500000
        self.cnn_desc_base = 0
        self.cnn_n_layer = 0
        self.cnn_cycles = 0
        self.cnn_macs = 0
        self.cnn_scratch = 0

        self.uart_rx: Deque[int] = deque()
        self.uart_tx = bytearray()
        self.gpio_out = 0x0F

        self.regs = [0] * 32
        self.pc = 0x80000000
        # Nếu là ảnh từ py2bin.py (có STARTUP dùng vài lệnh RV32C ở offset 0..0x91), nhảy thẳng vào trampoline 0x80000092
        if skip_c_startup and len(self.flash) > 0x92 and self.flash[:4] == bytes.fromhex("73700430"):
            self.pc = 0x80000092
        self.cycles = 0

    def preload_lprw(self, lprw_path: Path) -> None:
        """Nạp trước file Data/Models/lpr_weights.bin vào Desc/Weight BSRAM của FPGA."""
        raw = lprw_path.read_bytes()
        magic, ver, n_mod, n_lay, desc_off, data_off, total_b, crc, thr = struct.unpack_from("<4sHHIIIIIf", raw, 0)
        assert magic == b"LPRW", f"Invalid magic: {magic}"
        desc_b = raw[desc_off:data_off]
        weight_b = raw[data_off:]
        self.desc_ram[:len(desc_b)] = desc_b
        self.weight_ram[:len(weight_b)] = weight_b

    def preload_flash_lprw(self, lprw_path: Path) -> None:
        """Nạp lpr_weights.bin vào SPI Flash @ 0x700000 (CPU XIP 0x8010_0000) để test standalone."""
        raw = lprw_path.read_bytes()
        self.flash_lprw[:len(raw)] = raw

    def inject_camera_frame(self, gray_320x240: bytes) -> None:
        """Giả lập 1 khung ảnh OV5640 320x240 vừa hoàn tất vào Video FB."""
        assert len(gray_320x240) == 76800
        self.vid_fb[:] = gray_320x240
        self.vid_cam_active = 1
        self.vid_frame_cnt = (self.vid_frame_cnt + 1) & 0xFF

    def inject_native_frame(self, rgb565_le: bytes) -> None:
        """Publish an immutable 1280x720 frame; an existing pin retains its frame."""
        if len(rgb565_le) != 1280 * 720 * 2:
            raise ValueError("Expected one native RGB565 frame")
        self.vid_cam_active = 1
        self.vid_frame_cnt = (self.vid_frame_cnt + 1) & 0xFF
        self.hd_seq = (self.hd_seq + 1) & 0xFF
        self.hd_latest = bytes(rgb565_le)
        if self.hd_requested and self.hd_pinned is None:
            self.hd_pinned = self.hd_latest
            self.hd_pin_seq = self.hd_seq

    def get_osd_plates(self):
        """Đọc các biển số đã ghi lên thanh ghi HDMI OSD (0x400A_0010..)."""
        out = []
        for i in range(min(4, self.vid_osd_nbox)):
            off = 0x10 + i * 28
            xy0, xy1, sclen = struct.unpack_from("<III", self.vid_osd_regs, off)
            x0, y0 = xy0 & 0xFFFF, (xy0 >> 16) & 0xFFFF
            x1, y1 = xy1 & 0xFFFF, (xy1 >> 16) & 0xFFFF
            sc, tlen = sclen & 0xFF, (sclen >> 8) & 0xFF
            txt = bytes(self.vid_osd_regs[off + 12:off + 12 + min(12, tlen)]).decode("ascii", errors="replace")
            out.append({"box": [x0, y0, x1, y1], "score": sc, "text": txt})
        return out

    def _run_cnn_hw(self) -> None:
        """Thực thi chuỗi lớp CNN bit-exact khớp 100% lpr_cnn_core.v."""
        total_cyc = 0
        total_macs = 0
        for li in range(self.cnn_desc_base, self.cnn_desc_base + self.cnn_n_layer):
            w0, w1, w2, w3, w4, w5, w6, w7 = struct.unpack_from("<8I", self.desc_ram, li * 32)
            in_bank = w0 & 1
            out_bank = (w0 >> 16) & 1
            flags = w1 & 0xFF
            w_word_off = (w1 >> 8) & 0xFFFFFF
            h_in = w2 & 0xFFF
            w_in = (w2 >> 12) & 0xFFF
            c_in = w3 & 0x3FF
            c_out = (w3 >> 10) & 0x3FF
            q_word_off = w4

            relu = bool(flags & 1)
            pool2 = bool(flags & 2)
            pad_same = bool(flags & 4)
            signed_out = bool(flags & 8)

            h_conv = h_in if pad_same else (h_in - 2)
            w_conv = w_in if pad_same else (w_in - 2)
            h_out = (h_conv // 2) if pool2 else h_conv
            w_out = (w_conv // 2) if pool2 else w_conv

            n_tiles = (c_out + 15) // 16
            # Giải mã trọng số & Q-param từ weight_ram
            w_q = np.zeros((c_out, c_in, 3, 3), dtype=np.int8)
            off_b = w_word_off * 4
            for g in range(n_tiles):
                for ic in range(c_in):
                    blk = np.frombuffer(self.weight_ram, dtype=np.int8, count=144, offset=off_b).reshape(16, 3, 3)
                    off_b += 144
                    for p in range(16):
                        oc = g * 16 + p
                        if oc < c_out:
                            w_q[oc, ic] = blk[p]

            b_q = np.zeros(c_out, dtype=np.int32)
            mult = np.zeros(c_out, dtype=np.uint16)
            shift = np.zeros(c_out, dtype=np.uint8)
            q_b = q_word_off * 4
            for oc in range(c_out):
                bq_v, ms_v = struct.unpack_from("<iI", self.weight_ram, q_b + oc * 8)
                b_q[oc] = bq_v
                mult[oc] = ms_v & 0xFFFF
                shift[oc] = (ms_v >> 16) & 0x1F

            src_buf = self.pong_ram if in_bank else self.ping_ram
            dst_buf = self.pong_ram if out_bank else self.ping_ram
            x_q = np.frombuffer(src_buf, dtype=np.int8, count=c_in * h_in * w_in).reshape(c_in, h_in, w_in)
            ql = E.QLayer(
                f"L{li}", h_in, w_in, c_in, c_out, h_out, w_out,
                relu, pool2, pad_same, signed_out, 1.0, 1.0,
                w_q, b_q, mult, shift, in_bank, out_bank,
            )
            y_q = E.golden_conv_layer_int8(x_q, ql)
            y_bytes = y_q.tobytes()
            dst_buf[:len(y_bytes)] = y_bytes

            # Ước lượng chu kỳ khớp sát RTL lpr_cnn_core.v
            total_macs += h_conv * w_conv * c_in * c_out * 9
            total_cyc += n_tiles * (32 + h_conv * (c_in * (37 + 3 * w_in + w_conv + 8) + 16 * w_conv + 6))

        self.cnn_cycles = total_cyc
        self.cnn_macs = total_macs
        self.cnn_status = 0xA3500002  # done=1, busy=0

    def _mem_read(self, addr: int, size: int) -> int:
        addr &= 0xFFFFFFFF
        if addr < len(self.ddr):
            return int.from_bytes(self.ddr[addr:addr + size], "little")
        if 0x80000000 <= addr < 0x80000000 + len(self.flash):
            o = addr - 0x80000000
            return int.from_bytes(self.flash[o:o + size], "little")
        if 0x80100000 <= addr < 0x80100000 + len(self.flash_lprw):
            o = addr - 0x80100000
            return int.from_bytes(self.flash_lprw[o:o + size], "little")
        if 0xA0200000 <= addr < 0xA0200000 + len(self.dlm):
            o = addr - 0xA0200000
            return int.from_bytes(self.dlm[o:o + size], "little")
        if 0x00E00000 <= addr < 0x01000000:
            offset = addr - 0x00E00000
            if self.hd_pinned is None or offset + size > len(self.hd_pinned):
                return 0
            self.hd_reads += 1
            return int.from_bytes(self.hd_pinned[offset:offset + size], "little")
        if 0x01080000 <= addr < 0x01092C00:
            o = addr - 0x01080000
            b = self.vid_fb[o]
            return b if size == 1 else int.from_bytes(bytes([b] * size), "little")
        if 0x010A0000 <= addr < 0x010A0100:
            off = addr - 0x010A0000
            if off == 0x00: return self.vid_ctrl
            if off == 0x04: return 0xCA560005 | (self.vid_frame_cnt << 8) | (self.vid_cam_active << 3) | (int(self.hd_latest is not None) << 4)
            if off == 0x80: return (0x48440000 | (self.hd_pin_seq << 8) | int(self.hd_pinned is not None)) if self.native_video else 0
            if off == 0x84: return (0x53480000 | self.sharp_profile) if self.native_video else 0
            if off == 0x08: return self.vid_osd_nbox
            if off == 0x0C: return self.vid_osd_stats
            return int.from_bytes(self.vid_osd_regs[off:off + size], "little")
        if 0x01000000 <= addr < 0x01080000:
            reg = (addr >> 16) & 0xF
            off = addr & 0xFFFF
            if reg == 0:
                if off == 0x04: return self.cnn_status
                if off == 0x08: return self.cnn_desc_base
                if off == 0x0C: return self.cnn_n_layer
                if off == 0x10: return self.cnn_cycles
                if off == 0x14: return self.cnn_macs
                if off == 0x18: return 0x01001009
                if off == 0x1C: return self.cnn_scratch
                return 0
            if reg == 1:
                return int.from_bytes(self.desc_ram[off:off + size], "little")
            if reg == 2:
                return int.from_bytes(self.ping_ram[off:off + size], "little")
            if reg == 3:
                return int.from_bytes(self.pong_ram[off:off + size], "little")
            o = addr - 0x01040000
            return int.from_bytes(self.weight_ram[o:o + size], "little")
        if 0xF0300000 <= addr < 0xF0300100:
            off = addr - 0xF0300000
            if off == 0x34:  # LSR: bit5=THRE=1, bit0=DR
                return 0x60 | (1 if self.uart_rx else 0)
            if off == 0x20:  # RBR
                return self.uart_rx.popleft() if self.uart_rx else 0
            return 0
        if 0xF0700000 <= addr < 0xF0700100:
            return self.gpio_out
        raise RuntimeError(f"Invalid read @ 0x{addr:08x} (pc=0x{self.pc:08x})")

    def _mem_write(self, addr: int, size: int, val: int) -> None:
        addr &= 0xFFFFFFFF
        data = (val & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
        if addr < len(self.ddr):
            self.ddr[addr:addr + size] = data
            return
        if 0xA0200000 <= addr < 0xA0200000 + len(self.dlm):
            o = addr - 0xA0200000
            self.dlm[o:o + size] = data
            return
        if 0x01080000 <= addr < 0x01092C00:
            o = addr - 0x01080000
            if self.vid_ctrl & 2:
                self.vid_fb[o] = val & 0xFF
            return
        if 0x010A0000 <= addr < 0x010A0100:
            off = addr - 0x010A0000
            if off == 0x00: self.vid_ctrl = val & 0x3F
            elif off == 0x80:
                if self.native_video:
                    self.hd_requested = bool(val & 1)
                    if not self.hd_requested:
                        self.hd_pinned = None
                    elif self.hd_pinned is None and self.hd_latest is not None:
                        self.hd_pinned = self.hd_latest
                        self.hd_pin_seq = self.hd_seq
            elif off == 0x84:
                if self.native_video:
                    self.sharp_profile = min(val & 3, 2)
            elif off == 0x08:
                self.vid_osd_nbox = val & 0x7
                self.vid_osd_regs[:] = self.vid_osd_staging
            elif off == 0x0C: self.vid_osd_stats = val & 0xFFFFFFFF
            else: self.vid_osd_staging[off:off + size] = data
            return
        if 0x01000000 <= addr < 0x01080000:
            reg = (addr >> 16) & 0xF
            off = addr & 0xFFFF
            if reg == 0:
                if off == 0x00 and (val & 1):
                    self._run_cnn_hw()
                elif off == 0x04 and (val & 2):
                    self.cnn_status &= ~2
                elif off == 0x08:
                    self.cnn_desc_base = val & 0x1F
                elif off == 0x0C:
                    self.cnn_n_layer = val & 0x3F
                elif off == 0x1C:
                    self.cnn_scratch = val & 0xFFFFFFFF
                return
            if reg == 1:
                self.desc_ram[off:off + size] = data
                return
            if reg == 2:
                self.ping_ram[off:off + size] = data
                return
            if reg == 3:
                self.pong_ram[off:off + size] = data
                return
            o = addr - 0x01040000
            self.weight_ram[o:o + size] = data
            return
        if 0xF0300000 <= addr < 0xF0300100:
            off = addr - 0xF0300000
            if off == 0x20:  # THR (chỉ ghi khi DLAB=0)
                if getattr(self, "_uart_dlab", False):
                    return
                self.uart_tx.append(val & 0xFF)
            elif off == 0x2C:  # LCR
                self._uart_dlab = bool(val & 0x80)
            return
        if 0xF0700000 <= addr < 0xF0700100:
            off = addr - 0xF0700000
            if off == 0x2C:
                self.gpio_out &= ~(val & 0xFF)
            elif off == 0x30:
                self.gpio_out |= (val & 0xFF)
            return
        raise RuntimeError(f"Invalid write @ 0x{addr:08x} = 0x{val:08x} (pc=0x{self.pc:08x})")

    def run_until_uart_idle(self, max_steps: int = 20_000_000) -> int:
        """Chạy CPU cho tới khi tiêu thụ hết gói RX và chờ tiếp ở uart_getc."""
        regs = self.regs
        flash = self.flash
        idle_polls = 0
        last_idle_poll = None
        steps = 0
        while steps < max_steps:
            pc = self.pc
            foff = pc - 0x80000000
            inst = struct.unpack_from("<I", flash, foff)[0]
            op = inst & 0x7F
            rd = (inst >> 7) & 0x1F
            f3 = (inst >> 12) & 0x7
            rs1 = (inst >> 15) & 0x1F
            rs2 = (inst >> 20) & 0x1F
            f7 = (inst >> 25) & 0x7F
            next_pc = pc + 4

            if op == 0x37:  # LUI
                regs[rd] = inst & 0xFFFFF000
            elif op == 0x17:  # AUIPC
                regs[rd] = u32(pc + (inst & 0xFFFFF000))
            elif op == 0x6F:  # JAL
                imm = (
                    ((inst >> 31) << 20)
                    | (((inst >> 12) & 0xFF) << 12)
                    | (((inst >> 20) & 1) << 11)
                    | (((inst >> 21) & 0x3FF) << 1)
                )
                regs[rd] = next_pc
                next_pc = u32(pc + sext(imm, 21))
            elif op == 0x67:  # JALR
                imm = sext(inst >> 20, 12)
                t = next_pc
                next_pc = u32(regs[rs1] + imm) & ~1
                regs[rd] = t
            elif op == 0x63:  # BRANCH
                imm = (
                    ((inst >> 31) << 12)
                    | (((inst >> 7) & 1) << 11)
                    | (((inst >> 25) & 0x3F) << 5)
                    | (((inst >> 8) & 0xF) << 1)
                )
                a, b = regs[rs1], regs[rs2]
                take = False
                if f3 == 0: take = (a == b)
                elif f3 == 1: take = (a != b)
                elif f3 == 4: take = (s32(a) < s32(b))
                elif f3 == 5: take = (s32(a) >= s32(b))
                elif f3 == 6: take = (a < b)
                elif f3 == 7: take = (a >= b)
                if take:
                    next_pc = u32(pc + sext(imm, 13))
            elif op == 0x03:  # LOAD
                addr = u32(regs[rs1] + sext(inst >> 20, 12))
                if addr == 0xF0300034:
                    if not self.uart_rx:
                        # Main also reads camera/status RAM between polls. A
                        # UART TX write or a different poll site is progress.
                        poll = (pc, len(self.uart_tx))
                        idle_polls = idle_polls + 1 if poll == last_idle_poll else 1
                        last_idle_poll = poll
                        if idle_polls > 8:
                            break
                    else:
                        last_idle_poll = None
                        idle_polls = 0
                if f3 == 0: regs[rd] = u32(sext(self._mem_read(addr, 1), 8))
                elif f3 == 1: regs[rd] = u32(sext(self._mem_read(addr, 2), 16))
                elif f3 == 2: regs[rd] = self._mem_read(addr, 4)
                elif f3 == 4: regs[rd] = self._mem_read(addr, 1)
                elif f3 == 5: regs[rd] = self._mem_read(addr, 2)
            elif op == 0x23:  # STORE
                imm = ((inst >> 25) << 5) | ((inst >> 7) & 0x1F)
                addr = u32(regs[rs1] + sext(imm, 12))
                self._mem_write(addr, 1 << f3, regs[rs2])
            elif op == 0x13:  # OP-IMM
                imm = sext(inst >> 20, 12)
                a = regs[rs1]
                sh = rs2
                if f3 == 0: regs[rd] = u32(a + imm)
                elif f3 == 2: regs[rd] = 1 if s32(a) < imm else 0
                elif f3 == 3: regs[rd] = 1 if a < u32(imm) else 0
                elif f3 == 4: regs[rd] = u32(a ^ imm)
                elif f3 == 6: regs[rd] = u32(a | imm)
                elif f3 == 7: regs[rd] = u32(a & imm)
                elif f3 == 1: regs[rd] = u32(a << sh)
                elif f3 == 5:
                    regs[rd] = u32(s32(a) >> sh) if (f7 & 0x20) else (a >> sh)
            elif op == 0x33:  # OP (RV32I + RV32M)
                a, b = regs[rs1], regs[rs2]
                if f7 == 0x01:  # RV32M
                    if f3 == 0: regs[rd] = u32(s32(a) * s32(b))
                    elif f3 == 1: regs[rd] = u32((s32(a) * s32(b)) >> 32)
                    elif f3 == 2: regs[rd] = u32((s32(a) * b) >> 32)        # mulhsu
                    elif f3 == 3: regs[rd] = u32((a * b) >> 32)             # mulhu (64-bit math in gcc)
                    elif f3 == 4:  # div
                        sa, sb = s32(a), s32(b)
                        if sb == 0: regs[rd] = 0xFFFFFFFF
                        else: regs[rd] = u32(int(sa / sb))
                    elif f3 == 5:  # divu
                        regs[rd] = 0xFFFFFFFF if b == 0 else (a // b)
                    elif f3 == 6:  # rem
                        sa, sb = s32(a), s32(b)
                        if sb == 0: regs[rd] = a
                        else: regs[rd] = u32(sa - int(sa / sb) * sb)
                    elif f3 == 7:  # remu
                        regs[rd] = a if b == 0 else (a % b)
                else:
                    if f3 == 0: regs[rd] = u32(a - b) if (f7 & 0x20) else u32(a + b)
                    elif f3 == 1: regs[rd] = u32(a << (b & 0x1F))
                    elif f3 == 2: regs[rd] = 1 if s32(a) < s32(b) else 0
                    elif f3 == 3: regs[rd] = 1 if a < b else 0
                    elif f3 == 4: regs[rd] = a ^ b
                    elif f3 == 5:
                        sh = b & 0x1F
                        regs[rd] = u32(s32(a) >> sh) if (f7 & 0x20) else (a >> sh)
                    elif f3 == 6: regs[rd] = a | b
                    elif f3 == 7: regs[rd] = a & b
            elif op == 0x73:  # SYSTEM / CSR
                csr = (inst >> 20) & 0xFFF
                if csr in (0xB00, 0xC00):  # mcycle or its read-only cycle alias
                    regs[rd] = u32(self.cycles)
                else:
                    regs[rd] = 0
            else:
                raise RuntimeError(f"Unsupported opcode 0x{op:02x} inst=0x{inst:08x} @ pc=0x{pc:08x}")

            regs[0] = 0
            self.pc = next_pc
            self.cycles += 1
            steps += 1
        return steps

    def send_and_recv(self, cmd: int, payload: bytes = b"", max_steps: int = 50_000_000) -> Tuple[int, bytes]:
        pkt = pack_proto(cmd, payload)
        self.uart_rx.extend(pkt)
        self.run_until_uart_idle(max_steps=max_steps)
        return unpack_proto(self.uart_tx)


def main() -> None:
    bin_p = Path(sys.argv[1]) if len(sys.argv) > 1 else (PROJECT_ROOT / "Compilation_Tools" / "out" / "lpr_ae350_app.bin")
    lprw_p = PROJECT_ROOT / "Data" / "Models" / "lpr_weights.bin"
    print(f"[sim_rv32] Booting RV32IM binary: {bin_p.name} ({bin_p.stat().st_size} B)")
    sim = AE350Simulator(bin_p)
    sim.preload_lprw(lprw_p)
    sim.run_until_uart_idle(max_steps=100_000)

    # 1. Test PING
    rcmd, rpay = sim.send_and_recv(0x01)
    ver, st, cyc = struct.unpack("<III", rpay)
    assert rcmd == 0x01 and ver == 0x01001009, f"PING fail: {rcmd} {ver:08x}"
    print(f"  [PASS] CMD_PING      : HW_VER=0x{ver:08x}, STATUS=0x{st:08x}, mcycle={cyc}")

    # 2. Test DDR3 256 KB
    rcmd, rpay = sim.send_and_recv(0x02)
    errs, dt = struct.unpack("<II", rpay)
    assert rcmd == 0x02 and errs == 0
    print(f"  [PASS] CMD_DDR_TEST  : 256 KB DDR3 verified, errs={errs}, cpu_cycles={dt}")

    # 3. Test CRC16 on 320x240 image (76,800 B)
    import cv2
    te_dir = PROJECT_ROOT / "Data" / "Aug" / "plate" / "test_cam"
    if not (te_dir / "clean.txt").exists():
        te_dir = PROJECT_ROOT / "Data" / "Samples" / "test_cam"
    rel0 = (te_dir / "clean.txt").read_text().splitlines()[0].strip()
    img = cv2.imread(str(te_dir / rel0), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape == (240, 320)
    raw_img = img.tobytes()
    rcmd, rpay = sim.send_and_recv(0x06, raw_img)
    got_crc, = struct.unpack("<I", rpay)
    exp_crc = crc16_ccitt(raw_img)
    assert rcmd == 0x06 and got_crc == exp_crc
    print(f"  [PASS] CMD_CRC_MEM   : 320x240 (76,800 B) CRC16=0x{got_crc:04x} matches 100%!")

    # 4. Test Full End-to-End LPR Pipeline (Resize -> PlateNet-T+ -> NMS -> Crop -> PlateOCR_CTC -> CTC Decode)
    rcmd, rpay = sim.send_and_recv(0x05, raw_img)
    assert rcmd == 0x05
    n_det, t_pre, det_cyc, ocr_cyc, t_post = struct.unpack_from("<5I", rpay, 0)
    print(f"  [PASS] CMD_RUN_LPR   : n_det={n_det}, det_cyc={det_cyc:,}, ocr_cyc={ocr_cyc:,}")
    for i in range(n_det):
        x0, y0, x1, y1, sc, tlen = struct.unpack_from("<6H", rpay, 20 + i * 28)
        txt = rpay[20 + i * 28 + 12:20 + i * 28 + 12 + tlen].decode("ascii", errors="replace")
        print(f"         Plate #{i}: box=({x0},{y0})-({x1},{y1}) score={sc}/255 text='{txt}'")
    osd_hil = sim.get_osd_plates()
    assert len(osd_hil) == n_det and osd_hil[0]["text"] == "59A85353", f"HIL OSD mismatch: {osd_hil}"
    print(f"  [PASS] HDMI OSD(HIL) : mirrored image + OSD={osd_hil}")

    # 5. Test Standalone Mode (NO UART!): Flash @ 0x700000 auto-load -> Live OV5640 FB -> HDMI OSD
    sim2 = AE350Simulator(bin_p, native_video=False)
    sim2.preload_flash_lprw(lprw_p)
    sim2.inject_camera_frame(raw_img)
    sim2.run_until_uart_idle(max_steps=30_000_000)
    osd_cam = sim2.get_osd_plates()
    assert len(osd_cam) == 1 and osd_cam[0]["text"] == "59A85353", f"Standalone CAM->OSD fail: {osd_cam}"
    print(f"  [PASS] STANDALONE CAM: Flash auto-load + OV5640 FB -> FPGA CNN -> HDMI OSD={osd_cam}")

    # Keep the legacy FB black throughout. Each view and OCR must come from
    # the native frame. Verify the exact tensor given to the accelerator.
    class TraceNativeInput(AE350Simulator):
        def _run_cnn_hw(self) -> None:
            base = self.cnn_desc_base
            size = 160 * (128 if base == 0 else 48)
            self.inputs.append(bytes(self.ping_ram[:size]))
            super()._run_cnn_hw()
            if base == 0:
                self.detector_cycles += self.cnn_cycles

    sim3 = TraceNativeInput(bin_p)
    sim3.hd_seq = 255
    sim3.vid_frame_cnt = 254
    sim3.preload_flash_lprw(lprw_p)

    def check_native_frame(gray_hd, views, expected_box):
        high = gray_hd.astype(np.uint16)
        rgb = ((high >> 3) << 11) | ((high >> 2) << 5) | (high >> 3)
        sim3.inject_native_frame(rgb.astype("<u2").tobytes())
        sim3.inputs = []
        sim3.detector_cycles = 0
        before = sim3.hd_reads
        sim3.uart_tx.clear()
        for _ in range(200):
            sim3.run_until_uart_idle(max_steps=200_000)
            if b"ms\r\n" in sim3.uart_tx and b"[CAM #" in sim3.uart_tx:
                break
        osd = sim3.get_osd_plates()
        assert len(osd) == 1 and osd[0]["text"] == "59A85353", osd
        assert osd[0]["box"] == expected_box, osd
        assert sim3.hd_pinned is None and len(sim3.inputs) == len(views) + 1
        assert sim3.hd_reads - before == len(views) * 2 * 160 * 128 + 160 * 48
        assert sim3._mem_read(0x00030008, 4) == sim3.detector_cycles
        r, g, b = rgb >> 11, (rgb >> 5) & 63, rgb & 31
        luma = ((((r << 3) | (r >> 2)) + 2*((g << 2) | (g >> 4)) +
                 ((b << 3) | (b >> 2))) >> 2)
        for i, view in enumerate(views):
            ys = 3 * (np.arange(128) * 240 // 128)
            xs = 8 * np.arange(160)
            half_step = 4
            if view == "center":
                xs, ys, half_step = 320 + xs // 2, 180 + ys // 2, 2
            avg = (luma[np.ix_(ys, xs)] + luma[np.ix_(ys, xs + half_step)]) >> 1
            assert sim3.inputs[i] == (avg ^ 128).astype(np.uint8).tobytes()
        x0, y0, x1, y1 = expected_box
        ys = 3*y0 + np.arange(48) * (3*(y1-y0)) // 48
        xs = 4*x0 + np.arange(160) * (4*(x1-x0)) // 160
        assert sim3.inputs[-1] == (luma[np.ix_(ys, xs)] ^ 128).astype(np.uint8).tobytes()
        print(f"  [PASS] NATIVE HD: {' -> '.join(views)}, {sim3.hd_reads-before} RGB565 reads, det_cycles={sim3.detector_cycles}, box={expected_box}, OCR=59A85353")

    center = np.zeros((720, 1280), dtype=np.uint8)
    center[180:540, 320:960] = np.repeat(img[(2*np.arange(360)+1) // 3], 2, axis=1)
    full = np.repeat(np.repeat(img, 3, axis=0), 4, axis=1)
    edge = full[np.clip(np.arange(720) - 216, 0, 719)]
    check_native_frame(center, ["center"], [112, 100, 182, 136])
    before = sim3.hd_reads
    sim3.vid_frame_cnt = (sim3.vid_frame_cnt + 1) & 255  # VSYNC from rejected capture
    sim3.run_until_uart_idle(max_steps=50_000)
    assert sim3.hd_reads == before and sim3.hd_pinned is None
    check_native_frame(edge, ["center", "wide"], [64, 152, 204, 222])
    check_native_frame(center, ["center"], [112, 100, 182, 136])
    check_native_frame(center, ["wide"], [111, 102, 185, 141])
    for key in b"012":
        sim3.uart_rx.append(key)
        sim3.run_until_uart_idle(max_steps=50_000)
        assert sim3.sharp_profile == key - ord("0")
    print("  [PASS] HD frame-ID wrap, rejected frame, periodic wide scan and UART profiles 0/1/2")

    print("[sim_rv32] ALL RV32IM EXECUTABLE BINARY TESTS PASSED!")


if __name__ == "__main__":
    main()
