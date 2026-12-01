#!/usr/bin/env python3
"""
py2bin.py — Trình biên dịch trực tiếp Python -> mã máy RV32IM (.bin) cho Gowin AE350,
không qua C, không cần GCC/assembler.

Cách dùng:
    python3 py2bin.py led_blink.py -o out/led_blink.bin
    python3 py2bin.py uart.py img.py main.py -o out/lpr_app.bin

Ảnh đầu ra nạp trực tiếp vào SPI Flash @ 0x600000 (CPU chạy XIP tại 0x80000000),
ngăn xếp/dữ liệu trong DLM @ 0xA0200000 (đã bật I-cache + ILM + DLM byte-for-byte
theo start.S đã kiểm chứng trên board Tang Mega 138K Pro).

Tập con Python hỗ trợ (RV32IM + Zicsr):
  - Hằng số nguyên, bytes/str/tuple toàn cục đặt tự động trong .rodata (Flash XIP)
  - Hàm def (tối đa 8 tham số a0..a7), return expr, gọi hàm lồng nhau trong biểu thức
  - Phép toán 32-bit đầy đủ: + - * // % & | ^ << >> (số học có dấu), shr_u(x,n), ~, -x, not
  - So sánh có dấu đầy đủ: == != < <= > >=, kết hợp logic and / or
  - Điều khiển luồng: if/elif/else, while, for i in range(...), break, continue, pass
  - Truy cập MMIO & DDR3/BSRAM đọc & ghi: mem32[a], mem16[a], mem8[a], mem8s[a]
  - Thanh ghi chu kỳ thực CPU: rdcycle() (csrr mcycle @ 800 MHz)
  - Mảng tuple cục bộ & con trỏ .rodata (b"...", "...")
"""
from __future__ import annotations

import ast
import struct
import sys
from typing import Dict, List, Optional, Tuple

# ---- Đoạn khởi động = start.S (csrci mstatus, bật I-cache, ILM 0xA0000000, DLM 0xA0200000) ----
STARTUP = bytes.fromhex(
    "7370043073e0a07cf32200fc93d2c200"   # csrci mstatus,8 ; csrsi mcache_ctl,1 ; csrr micm_cfg ; srli ; andi
    "93f2720063870200b70200a085027390"   # andi ; beqz ; lui 0xA0000 ; addi 1 ; csrw milmb
    "027cf32210fc93d2c20093f272006387"   # csrr mdcm_cfg ; srli ; andi ; beqz
    "0200b70220a085027390127c97012020"   # lui 0xA0200 ; addi 1 ; csrw mdlmb ; auipc gp
    "9381417c172120201301c1fb97022020"   # gp ; auipc sp ; sp=_stack_top ; auipc t0 (_sbss)
    "938242fb170320201303c3fa63f66200"   # t1 (_ebss) ; bgeu
    "23a002009102ddbf97022020938282f9"   # clear bss loop ; copy .data setup
    "17032020130303f9970300009383c308"
    "63f9620003ae030023a0c20191029103"   # copy .data loop
    "c5bf"                               # len = 0x92 (146 B), sau đó là entry trampoline
)

FLASH_BASE = 0x80000000
DLM_STACK_TOP = 0xA020F800               # 62 KB stack trong DLM 64 KB (0xA0200000..0xA020FFFF)

X0, RA, SP, S0 = 0, 1, 2, 8
T0, T1, T2 = 5, 6, 7
A = [10, 11, 12, 13, 14, 15, 16, 17]     # a0..a7


# ---- Bộ mã hóa lệnh RV32IM + Zicsr ----
def R(f7: int, rs2: int, rs1: int, f3: int, rd: int, op: int) -> int:
    return ((f7 & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 0x7) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def I(imm: int, rs1: int, f3: int, rd: int, op: int) -> int:
    return ((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 0x7) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def S(imm: int, rs2: int, rs1: int, f3: int) -> int:
    return (((imm >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 0x7) << 12) | ((imm & 0x1F) << 7) | 0x23


def U(imm20: int, rd: int, op: int) -> int:
    return ((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def B(off: int, rs2: int, rs1: int, f3: int) -> int:
    if off < -4096 or off > 4094 or (off & 1):
        raise SystemExit(f"Loi nhanh vuot tam B-type: offset={off}")
    return (
        (((off >> 12) & 1) << 31)
        | (((off >> 5) & 0x3F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | (((off >> 1) & 0xF) << 8)
        | (((off >> 11) & 1) << 7)
        | 0x63
    )


def J(off: int, rd: int) -> int:
    if off < -(1 << 20) or off > (1 << 20) - 2 or (off & 1):
        raise SystemExit(f"Loi nhay vuot tam J-type: offset={off}")
    return (
        (((off >> 20) & 1) << 31)
        | (((off >> 1) & 0x3FF) << 21)
        | (((off >> 11) & 1) << 20)
        | (((off >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | 0x6F
    )


def CSRR(csr: int, rd: int) -> int:
    return I(csr, 0, 2, rd, 0x73)        # csrrs rd, csr, x0


ALU = {
    ast.Add:      (0x00, 0),   # add
    ast.Sub:      (0x20, 0),   # sub
    ast.Mult:     (0x01, 0),   # mul  (RV32M)
    ast.FloorDiv: (0x01, 4),   # div  (RV32M signed)
    ast.Mod:      (0x01, 6),   # rem  (RV32M signed)
    ast.BitOr:    (0x00, 6),   # or
    ast.BitAnd:   (0x00, 7),   # and
    ast.BitXor:   (0x00, 4),   # xor
    ast.LShift:   (0x00, 1),   # sll
    ast.RShift:   (0x20, 5),   # sra  (arithmetic signed shift right)
}

MEM_LOAD = {
    "mem32": 2,   # lw
    "mem16": 5,   # lhu
    "mem16s": 1,  # lh
    "mem8":  4,   # lbu
    "mem8s": 0,   # lb
}

MEM_STORE = {
    "mem32":  2,  # sw
    "mem16":  1,  # sh
    "mem16s": 1,  # sh
    "mem8":   0,  # sb
    "mem8s":  0,  # sb
}


class RodataPool:
    """Quản lý vùng .rodata (bytes, chuỗi kết thúc NUL, bảng hằng số word/byte) đặt trong Flash XIP."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.cache: Dict[bytes, int] = {}

    def add(self, data: bytes, align: int = 4) -> int:
        if align == 1 and data in self.cache:
            return self.cache[data]
        while len(self.buf) % align != 0:
            self.buf.append(0)
        off = len(self.buf)
        self.buf.extend(data)
        if align == 1:
            self.cache[data] = off
        return off


class Fn:
    """Trình sinh mã máy RV32IM dùng frame pointer s0 + ngăn xếp biểu thức an toàn tuyệt đối."""

    def __init__(
        self,
        node: ast.FunctionDef,
        consts: Dict[str, int],
        rodata_syms: Dict[str, int],
        rodata: RodataPool,
        fn_names: set,
    ) -> None:
        self.node = node
        self.consts = consts
        self.rodata_syms = rodata_syms
        self.rodata = rodata
        self.fn_names = fn_names
        self.code: List[int] = []
        self.fix: List[Tuple[int, object, str, object]] = []
        self.lab: Dict[int, int] = {}
        self.nlab = 0
        self.locals: Dict[str, Tuple[int, int]] = {}  # name -> (offset_from_s0_neg, words)
        self.loops: List[Tuple[int, int]] = []        # stack of (continue_label, break_label)

        # Thu thập toàn bộ biến cục bộ và tham số
        n_args = len(node.args.args)
        if n_args > 8:
            raise SystemExit(f"Ham {node.name}: toi da 8 tham so (nhan {n_args})")

        off = 8  # [s0-4]=ra, [s0-8]=saved s0
        def add_local(name: str, words: int = 1) -> None:
            nonlocal off
            if name not in self.locals:
                off += 4 * words
                self.locals[name] = (-off, words)

        for a in node.args.args:
            add_local(a.arg)
        for s in ast.walk(node):
            if isinstance(s, ast.Assign):
                t = s.targets[0]
                if isinstance(t, ast.Name):
                    w = len(s.value.elts) if isinstance(s.value, ast.Tuple) else 1
                    add_local(t.id, w)
            elif isinstance(s, ast.For) and isinstance(s.target, ast.Name):
                add_local(s.target.id)
            elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                add_local(s.target.id)

        self.frame = (off + 15) & ~15
        self.epilogue_lab = self.label()

        # Prologue: thiết lập frame và s0 = sp + frame
        self.emit_addi(SP, SP, -self.frame)
        self.emit_sw_fp(RA, self.frame - 4, base=SP)
        self.emit_sw_fp(S0, self.frame - 8, base=SP)
        self.emit_addi(S0, SP, self.frame)

        for i, a in enumerate(node.args.args):
            self.store_local(a.arg, A[i])

        self.body(node.body)

        # Mặc định return 0 nếu rơi xuống cuối hàm
        self.li(A[0], 0)
        self.place(self.epilogue_lab)

        # Epilogue: khôi phục sp, s0, ra và ret
        self.emit_addi(SP, S0, -self.frame)
        self.emit_lw_fp(RA, self.frame - 4, base=SP)
        self.emit_lw_fp(S0, self.frame - 8, base=SP)
        self.emit_addi(SP, SP, self.frame)
        self.emit(I(0, RA, 0, X0, 0x67))  # ret

    # ---- Tiện ích phát mã & tải/lưu ----
    def emit(self, w: int) -> None:
        self.code.append(w & 0xFFFFFFFF)

    def label(self) -> int:
        self.nlab += 1
        return self.nlab

    def place(self, l: int) -> None:
        self.lab[l] = len(self.code)

    def jump(self, l: int, rd: int = X0) -> None:
        self.fix.append((len(self.code), l, "j", rd))
        self.emit(0)

    def branch_far(self, f3: int, rs1: int, rs2: int, target_lab: int) -> None:
        """Nhánh có điều kiện an toàn mọi khoảng cách (tránh giới hạn ±4KB B-type)."""
        # Dùng nhánh ngược bỏ qua 1 lệnh jal khi cần: beq/bne/blt/bge -> invert f3^1 nhảy qua +8
        inv_f3 = f3 ^ 1
        self.emit(B(8, rs2, rs1, inv_f3))
        self.jump(target_lab)

    def emit_addi(self, rd: int, rs1: int, imm: int) -> None:
        if -2048 <= imm <= 2047:
            self.emit(I(imm, rs1, 0, rd, 0x13))
        else:
            self.li(T2, imm)
            self.emit(R(0, T2, rs1, 0, rd, 0x33))

    def emit_lw_fp(self, rd: int, off: int, base: int = S0) -> None:
        if -2048 <= off <= 2047:
            self.emit(I(off, base, 2, rd, 0x03))
        else:
            self.li(T2, off)
            self.emit(R(0, base, T2, 0, T2, 0x33))
            self.emit(I(0, T2, 2, rd, 0x03))

    def emit_sw_fp(self, rs: int, off: int, base: int = S0) -> None:
        if -2048 <= off <= 2047:
            self.emit(S(off, rs, base, 2))
        else:
            self.li(T2, off)
            self.emit(R(0, base, T2, 0, T2, 0x33))
            self.emit(S(0, rs, T2, 2))

    def load_local(self, name: str, rd: int) -> None:
        off, _ = self.locals[name]
        self.emit_lw_fp(rd, off, base=S0)

    def store_local(self, name: str, rs: int) -> None:
        off, _ = self.locals[name]
        self.emit_sw_fp(rs, off, base=S0)

    def push(self, reg: int) -> None:
        self.emit(I(-4, SP, 0, SP, 0x13))
        self.emit(S(0, reg, SP, 2))

    def pop(self, reg: int) -> None:
        self.emit(I(0, SP, 2, reg, 0x03))
        self.emit(I(4, SP, 0, SP, 0x13))

    def li(self, rd: int, v: int) -> None:
        v &= 0xFFFFFFFF
        sv = v - (1 << 32) if (v & 0x80000000) else v
        if -2048 <= sv < 2048:
            self.emit(I(sv, X0, 0, rd, 0x13))
            return
        hi = ((v + 0x800) >> 12) & 0xFFFFF
        lo = v - ((hi << 12) & 0xFFFFFFFF)
        lo = lo - (1 << 32) if (lo & 0x80000000) else lo
        self.emit(U(hi, rd, 0x37))
        if lo:
            self.emit(I(lo, rd, 0, rd, 0x13))

    def load_rodata_addr(self, rd: int, ro_off: int) -> None:
        self.fix.append((len(self.code), ro_off, "ro_hi", rd))
        self.emit(0)
        self.fix.append((len(self.code), ro_off, "ro_lo", rd))
        self.emit(0)

    def const_int(self, n: ast.AST) -> Optional[int]:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, bool)):
            return int(n.value)
        if isinstance(n, ast.Name) and n.id in self.consts and n.id not in self.locals:
            return int(self.consts[n.id])
        # Chỉ tính gấp hằng nếu không có lời gọi hàm hay truy cập biến cục bộ/mem
        for sub in ast.walk(n):
            if isinstance(sub, (ast.Call, ast.Subscript)):
                return None
            if isinstance(sub, ast.Name) and (sub.id in self.locals or sub.id not in self.consts):
                return None
        try:
            v = eval(compile(ast.Expression(n), "<c>", "eval"), {"__builtins__": {}}, dict(self.consts))
            if isinstance(v, (int, bool)):
                return int(v)
        except Exception:
            pass
        return None

    # ---- Sinh mã biểu thức -> kết quả luôn nằm trong thanh ghi T0 ----
    def eval_expr(self, n: ast.AST) -> None:
        c = self.const_int(n)
        if c is not None:
            self.li(T0, c)
            return

        if isinstance(n, ast.Constant) and isinstance(n.value, (bytes, str)):
            raw = n.value if isinstance(n.value, bytes) else n.value.encode("utf8")
            off = self.rodata.add(raw + b"\x00", align=1)
            self.load_rodata_addr(T0, off)
            return

        if isinstance(n, ast.Name):
            if n.id in self.locals:
                self.load_local(n.id, T0)
                return
            if n.id in self.rodata_syms:
                self.load_rodata_addr(T0, self.rodata_syms[n.id])
                return
            raise SystemExit(f"Bien chua khai bao trong {self.node.name}: {n.id}")

        if isinstance(n, ast.UnaryOp):
            self.eval_expr(n.operand)
            if isinstance(n.op, ast.USub):
                self.emit(R(0x20, T0, X0, 0, T0, 0x33))       # sub t0, x0, t0
            elif isinstance(n.op, ast.Invert):
                self.emit(I(-1, T0, 4, T0, 0x13))             # xori t0, t0, -1
            elif isinstance(n.op, ast.Not):
                self.emit(I(1, T0, 3, T0, 0x13))              # sltiu t0, t0, 1
            elif isinstance(n.op, ast.UAdd):
                pass
            else:
                raise SystemExit("UnaryOp chua ho tro: " + ast.dump(n))
            return

        if isinstance(n, ast.BinOp):
            self.eval_expr(n.left)
            self.push(T0)
            self.eval_expr(n.right)
            self.emit(I(0, T0, 0, T1, 0x13))                  # mv t1, t0 (right)
            self.pop(T0)                                      # t0 = left
            op_t = type(n.op)
            if op_t not in ALU:
                raise SystemExit("Toan tu chua ho tro: " + ast.dump(n))
            f7, f3 = ALU[op_t]
            self.emit(R(f7, T1, T0, f3, T0, 0x33))
            return

        if isinstance(n, ast.Compare):
            # Hỗ trợ chuỗi so sánh đơn (a op b) -> kết quả 0/1 trong T0
            self.eval_expr(n.left)
            self.push(T0)
            self.eval_expr(n.comparators[0])
            self.emit(I(0, T0, 0, T1, 0x13))                  # t1 = right
            self.pop(T0)                                      # t0 = left
            op = type(n.ops[0])
            if op is ast.Eq:
                self.emit(R(0x20, T1, T0, 0, T0, 0x33))       # sub
                self.emit(I(1, T0, 3, T0, 0x13))              # sltiu 1
            elif op is ast.NotEq:
                self.emit(R(0x20, T1, T0, 0, T0, 0x33))
                self.emit(R(0x00, T0, X0, 3, T0, 0x33))       # sltu t0, x0, t0
            elif op is ast.Lt:
                self.emit(R(0x00, T1, T0, 2, T0, 0x33))       # slt t0, t0, t1
            elif op is ast.Gt:
                self.emit(R(0x00, T0, T1, 2, T0, 0x33))       # slt t0, t1, t0
            elif op is ast.LtE:
                self.emit(R(0x00, T0, T1, 2, T0, 0x33))       # t1 < t0 ?
                self.emit(I(1, T0, 4, T0, 0x13))              # xori 1
            elif op is ast.GtE:
                self.emit(R(0x00, T1, T0, 2, T0, 0x33))       # t0 < t1 ?
                self.emit(I(1, T0, 4, T0, 0x13))              # xori 1
            else:
                raise SystemExit("So sanh chua ho tro: " + ast.dump(n))
            return

        if isinstance(n, ast.BoolOp):
            l_end = self.label()
            is_and = isinstance(n.op, ast.And)
            for idx, v in enumerate(n.values):
                self.eval_expr(v)
                if idx + 1 < len(n.values):
                    if is_and:
                        self.branch_far(0, T0, X0, l_end)     # if == 0 -> short-circuit
                    else:
                        self.branch_far(1, T0, X0, l_end)     # if != 0 -> short-circuit
            self.place(l_end)
            return

        if isinstance(n, ast.IfExp):
            l_else, l_end = self.label(), self.label()
            self.jump_if_false(n.test, l_else)
            self.eval_expr(n.body)
            self.jump(l_end)
            self.place(l_else)
            self.eval_expr(n.orelse)
            self.place(l_end)
            return

        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            name = n.value.id
            if name in MEM_LOAD:
                self.eval_expr(n.slice)
                self.emit(I(0, T0, MEM_LOAD[name], T0, 0x03))
                return
            if name in self.locals:
                off, _ = self.locals[name]
                self.eval_expr(n.slice)
                self.emit(I(2, T0, 1, T0, 0x13))              # slli t0, t0, 2
                self.emit(R(0, S0, T0, 0, T0, 0x33))          # add t0, s0, t0
                self.emit_lw_fp(T0, off, base=T0)
                return
            if name in self.rodata_syms:
                # Truy cập bảng byte trong .rodata (arr[i] -> lbu)
                self.eval_expr(n.slice)
                self.push(T0)
                self.load_rodata_addr(T1, self.rodata_syms[name])
                self.pop(T0)
                self.emit(R(0, T1, T0, 0, T0, 0x33))
                self.emit(I(0, T0, 4, T0, 0x03))              # lbu
                return
            raise SystemExit(f"Subscript chua ho tro: {name}")

        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            fname = n.func.id
            # Intrinsic 1: rdcycle() -> csrr t0, mcycle (0xC00)
            if fname == "rdcycle":
                self.emit(CSRR(0xC00, T0))
                return
            # Intrinsic 2: shr_u(x, s) -> logical right shift (srl)
            if fname == "shr_u":
                self.eval_expr(n.args[0])
                self.push(T0)
                self.eval_expr(n.args[1])
                self.emit(I(0, T0, 0, T1, 0x13))
                self.pop(T0)
                self.emit(R(0x00, T1, T0, 5, T0, 0x33))       # srl
                return
            # Intrinsic 3: udiv(a, b) / urem(a, b) / ltu(a, b)
            if fname in ("udiv", "urem", "ltu"):
                self.eval_expr(n.args[0])
                self.push(T0)
                self.eval_expr(n.args[1])
                self.emit(I(0, T0, 0, T1, 0x13))
                self.pop(T0)
                if fname == "udiv":
                    self.emit(R(0x01, T1, T0, 5, T0, 0x33))   # divu
                elif fname == "urem":
                    self.emit(R(0x01, T1, T0, 7, T0, 0x33))   # remu
                else:
                    self.emit(R(0x00, T1, T0, 3, T0, 0x33))   # sltu
                return
            # Intrinsic 4: mulh(a, b) -> upper 32 bits of signed 32x32 multiply (for 48-bit requant!)
            if fname == "mulh":
                self.eval_expr(n.args[0])
                self.push(T0)
                self.eval_expr(n.args[1])
                self.emit(I(0, T0, 0, T1, 0x13))
                self.pop(T0)
                self.emit(R(0x01, T1, T0, 1, T0, 0x33))       # mulh
                return

            # Gọi hàm Python thường (tối đa 8 đối số đẩy lên stack rồi pop vào a0..a7)
            if fname not in self.fn_names:
                raise SystemExit(f"Ham chua dinh nghia: {fname}")
            nargs = len(n.args)
            if nargs > 8:
                raise SystemExit(f"Goi {fname}: qua 8 doi so")
            for a in n.args:
                self.eval_expr(a)
                self.push(T0)
            for i in range(nargs - 1, -1, -1):
                self.pop(A[i])
            self.fix.append((len(self.code), fname, "call", None))
            self.emit(0)
            self.emit(I(0, A[0], 0, T0, 0x13))                # mv t0, a0
            return

        raise SystemExit("Khong ho tro bieu thuc: " + ast.dump(n)[:120])

    def jump_if_false(self, n: ast.AST, target: int) -> None:
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            self.eval_expr(n.left)
            self.push(T0)
            self.eval_expr(n.comparators[0])
            self.emit(I(0, T0, 0, T1, 0x13))
            self.pop(T0)
            op = type(n.ops[0])
            # Nhảy tới target khi điều kiện SAI (signed RV32 branches)
            if op is ast.Eq:
                self.branch_far(1, T0, T1, target)            # bne
            elif op is ast.NotEq:
                self.branch_far(0, T0, T1, target)            # beq
            elif op is ast.Lt:
                self.branch_far(5, T0, T1, target)            # bge  (t0 >= t1)
            elif op is ast.GtE:
                self.branch_far(4, T0, T1, target)            # blt  (t0 <  t1)
            elif op is ast.Gt:
                self.branch_far(5, T1, T0, target)            # bge t1, t0 (t1 >= t0 -> t0 <= t1)
            elif op is ast.LtE:
                self.branch_far(4, T1, T0, target)            # blt t1, t0 (t1 <  t0 -> t0 >  t1)
            else:
                raise SystemExit("So sanh chua ho tro")
            return
        self.eval_expr(n)
        self.branch_far(0, T0, X0, target)                    # beq t0, x0

    # ---- Sinh mã câu lệnh ----
    def body(self, stmts: List[ast.stmt]) -> None:
        for s in stmts:
            self.stmt(s)

    def stmt(self, n: ast.stmt) -> None:
        if isinstance(n, ast.ImportFrom) or isinstance(n, ast.Import):
            return
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
            return
        if isinstance(n, ast.Pass):
            self.emit(0x00000013)                             # nop
            return
        if isinstance(n, ast.Expr):
            self.eval_expr(n.value)
            return
        if isinstance(n, ast.Return):
            if n.value is not None:
                self.eval_expr(n.value)
                self.emit(I(0, T0, 0, A[0], 0x13))            # mv a0, t0
            else:
                self.li(A[0], 0)
            self.jump(self.epilogue_lab)
            return
        if isinstance(n, ast.Break):
            if not self.loops:
                raise SystemExit("break ngoai vong lap")
            self.jump(self.loops[-1][1])
            return
        if isinstance(n, ast.Continue):
            if not self.loops:
                raise SystemExit("continue ngoai vong lap")
            self.jump(self.loops[-1][0])
            return
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            self.load_local(n.target.id, T0)
            self.push(T0)
            self.eval_expr(n.value)
            self.emit(I(0, T0, 0, T1, 0x13))
            self.pop(T0)
            f7, f3 = ALU[type(n.op)]
            self.emit(R(f7, T1, T0, f3, T0, 0x33))
            self.store_local(n.target.id, T0)
            return
        if isinstance(n, ast.Assign):
            t = n.targets[0]
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in MEM_STORE:
                self.eval_expr(t.slice)
                self.push(T0)
                self.eval_expr(n.value)
                self.pop(T1)                                  # t1 = addr, t0 = val
                self.emit(S(0, T0, T1, MEM_STORE[t.value.id]))
                return
            if isinstance(t, ast.Name):
                off, _ = self.locals[t.id]
                if isinstance(n.value, ast.Tuple):
                    for k, e in enumerate(n.value.elts):
                        self.eval_expr(e)
                        self.emit_sw_fp(T0, off + 4 * k, base=S0)
                else:
                    self.eval_expr(n.value)
                    self.store_local(t.id, T0)
                return
            raise SystemExit("Gan chua ho tro: " + ast.dump(n)[:100])
        if isinstance(n, ast.If):
            l_else, l_end = self.label(), self.label()
            self.jump_if_false(n.test, l_else)
            self.body(n.body)
            if n.orelse:
                self.jump(l_end)
            self.place(l_else)
            if n.orelse:
                self.body(n.orelse)
                self.place(l_end)
            return
        if isinstance(n, ast.While):
            l_top, l_end = self.label(), self.label()
            self.place(l_top)
            if not (isinstance(n.test, ast.Constant) and n.test.value is True):
                self.jump_if_false(n.test, l_end)
            self.loops.append((l_top, l_end))
            self.body(n.body)
            self.loops.pop()
            self.jump(l_top)
            self.place(l_end)
            return
        if isinstance(n, ast.For):
            if not (isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name) and n.iter.func.id == "range"):
                raise SystemExit("for chi ho tro range(...)")
            a = n.iter.args
            if len(a) == 1:
                lo, hi, step = ast.Constant(0), a[0], ast.Constant(1)
            elif len(a) == 2:
                lo, hi, step = a[0], a[1], ast.Constant(1)
            else:
                lo, hi, step = a[0], a[1], a[2]
            vname = n.target.id
            l_top, l_cont, l_end = self.label(), self.label(), self.label()
            self.eval_expr(lo)
            self.store_local(vname, T0)
            self.place(l_top)
            self.load_local(vname, T0)
            self.push(T0)
            self.eval_expr(hi)
            self.emit(I(0, T0, 0, T1, 0x13))                  # t1 = hi
            self.pop(T0)                                      # t0 = i
            self.branch_far(5, T0, T1, l_end)                 # bge i, hi -> end
            self.loops.append((l_cont, l_end))
            self.body(n.body)
            self.loops.pop()
            self.place(l_cont)
            self.load_local(vname, T0)
            self.push(T0)
            self.eval_expr(step)
            self.emit(I(0, T0, 0, T1, 0x13))
            self.pop(T0)
            self.emit(R(0, T1, T0, 0, T0, 0x33))              # i += step
            self.store_local(vname, T0)
            self.jump(l_top)
            self.place(l_end)
            return
        raise SystemExit("Khong ho tro lenh: " + ast.dump(n)[:120])


def compile_py(paths) -> bytes:
    if isinstance(paths, str):
        paths = [paths]

    consts: Dict[str, int] = {}
    rodata = RodataPool()
    rodata_syms: Dict[str, int] = {}
    funcs: List[ast.FunctionDef] = []
    seen: Dict[str, str] = {}

    for path in paths:
        tree = ast.parse(open(path, encoding="utf8").read(), filename=path)
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                name = n.targets[0].id
                if name in consts or name in rodata_syms:
                    raise SystemExit(f'{path}: hang so "{name}" bi trung')
                val = eval(compile(ast.Expression(n.value), path, "eval"), {"__builtins__": {}}, dict(consts))
                if isinstance(val, (int, bool)):
                    consts[name] = int(val)
                elif isinstance(val, (bytes, bytearray)):
                    rodata_syms[name] = rodata.add(bytes(val), align=4)
                elif isinstance(val, str):
                    rodata_syms[name] = rodata.add(val.encode("utf8") + b"\x00", align=1)
                elif isinstance(val, (tuple, list)):
                    # Bảng byte nếu mọi phần tử 0..255, ngược lại bảng word 32-bit
                    if all(isinstance(x, int) and 0 <= x <= 255 for x in val):
                        rodata_syms[name] = rodata.add(bytes(val), align=4)
                    else:
                        rodata_syms[name] = rodata.add(struct.pack(f"<{len(val)}i", *[int(x) for x in val]), align=4)
                else:
                    raise SystemExit(f'{path}: kieu hang so "{name}" chua ho tro: {type(val)}')
            elif isinstance(n, ast.FunctionDef):
                if n.name in seen:
                    raise SystemExit(f'{path}: ham "{n.name}" bi trung voi {seen[n.name]}')
                seen[n.name] = path
                funcs.append(n)

    fn_names = {f.name for f in funcs}
    if "main" not in fn_names:
        raise SystemExit("Thieu ham main()")

    # Entry trampoline ngay sau STARTUP:
    #   lui sp, hi(DLM_STACK_TOP) ; addi sp, sp, lo(DLM_STACK_TOP) ; jal ra, main ; j .
    entry = len(STARTUP)
    trampoline: List[int] = []
    hi_sp = ((DLM_STACK_TOP + 0x800) >> 12) & 0xFFFFF
    lo_sp = DLM_STACK_TOP - ((hi_sp << 12) & 0xFFFFFFFF)
    lo_sp = lo_sp - (1 << 32) if (lo_sp & 0x80000000) else lo_sp
    trampoline.append(U(hi_sp, SP, 0x37))
    if lo_sp:
        trampoline.append(I(lo_sp, SP, 0, SP, 0x13))
    call_main_idx = len(trampoline)
    trampoline.append(0)  # placeholder: jal ra, main
    trampoline.append(J(0, X0))

    pos = entry + 4 * len(trampoline)
    addr: Dict[str, int] = {}
    compiled: List[Tuple[Fn, int]] = []
    for f in funcs:
        fn = Fn(f, consts, rodata_syms, rodata, fn_names)
        addr[f.name] = pos
        compiled.append((fn, pos))
        pos += 4 * len(fn.code)

    # Căn chỉnh .rodata theo biên 4 byte ngay sau .text
    while pos % 4 != 0:
        pos += 1
    rodata_base = FLASH_BASE + pos

    # Hoàn thiện trampoline gọi main()
    call_here = entry + 4 * call_main_idx
    trampoline[call_main_idx] = J(addr["main"] - call_here, RA)

    out = bytearray(STARTUP)
    for w in trampoline:
        out.extend(struct.pack("<I", w & 0xFFFFFFFF))

    for fn, base in compiled:
        fixes_at: Dict[int, Tuple[object, str, object]] = {idx: (l, k, e) for (idx, l, k, e) in fn.fix}
        for i, w in enumerate(fn.code):
            if i in fixes_at:
                l, kind, extra = fixes_at[i]
                here = base + 4 * i
                if kind == "call":
                    w = J(addr[str(l)] - here, RA)
                elif kind == "j":
                    off = base + 4 * fn.lab[int(l)] - here
                    w = J(off, int(extra))
                elif kind == "ro_hi":
                    target = (rodata_base + int(l)) & 0xFFFFFFFF
                    hi = ((target + 0x800) >> 12) & 0xFFFFF
                    w = U(hi, int(extra), 0x37)
                elif kind == "ro_lo":
                    target = (rodata_base + int(l)) & 0xFFFFFFFF
                    hi = ((target + 0x800) >> 12) & 0xFFFFF
                    lo = target - ((hi << 12) & 0xFFFFFFFF)
                    lo = lo - (1 << 32) if (lo & 0x80000000) else lo
                    w = I(lo, int(extra), 0, int(extra), 0x13)
            out.extend(struct.pack("<I", w & 0xFFFFFFFF))

    while len(out) % 4 != 0:
        out.append(0)
    out.extend(rodata.buf)
    return bytes(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    outp = "out.bin"
    if "-o" in args:
        i = args.index("-o")
        outp = args[i + 1]
        args = args[:i] + args[i + 2:]
    data = compile_py(args)
    open(outp, "wb").write(data)
    print(f'{" + ".join(args)} -> {outp}: {len(data)} byte')
