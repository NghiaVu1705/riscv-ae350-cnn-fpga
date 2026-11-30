#!/usr/bin/env python3
"""
py2bin.py - bien dich TRUC TIEP file .py thanh file .bin cho Gowin AE350 (RV32),
khong qua C, khong can gcc/assembler.

    python3 py2bin.py led_blink.py -o led_blink.bin

Ket qua cung kieu voi led_blink.bin cua ban: nap o flash 0x600000 (CPU thay
0x80000000), data/stack trong DLM 0xA0200000. Doan khoi dong (start.S) la
byte-for-byte nhu ban C, phan con lai la ma may do chuong trinh nay sinh ra
tu cay cu phap (ast) cua Python.

Tap con Python ho tro: hang so nguyen, def (toi da 4 tham so), if/else,
while, for i in range(...), gan / += / -=, tuple hang so, bits[i],
mem32[addr] = val, pass (=nop), goi ham dang cau lenh.
"""
import ast, sys, struct

# ---- doan khoi dong = start.S (csrci mstatus, I-cache, ILM/DLM, sp, gp, bss, .data) ----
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
    "c5bf")                              # (len 0x92) ; sau do: jal ra,main ; j .

X0, RA, SP = 0, 1, 2
A = [10, 11, 12, 13]
T = [5, 6, 7, 28, 29, 30, 31]

def R(f7, rs2, rs1, f3, rd, op): return (f7<<25)|(rs2<<20)|(rs1<<15)|(f3<<12)|(rd<<7)|op
def I(imm, rs1, f3, rd, op):      return ((imm & 0xfff)<<20)|(rs1<<15)|(f3<<12)|(rd<<7)|op
def S(imm, rs2, rs1, f3):         return (((imm>>5)&0x7f)<<25)|(rs2<<20)|(rs1<<15)|(f3<<12)|((imm&0x1f)<<7)|0x23
def U(imm20, rd, op):             return ((imm20 & 0xfffff)<<12)|(rd<<7)|op
def B(off, rs2, rs1, f3):
    return (((off>>12)&1)<<31)|(((off>>5)&0x3f)<<25)|(rs2<<20)|(rs1<<15)|(f3<<12)|(((off>>1)&0xf)<<8)|(((off>>11)&1)<<7)|0x63
def J(off, rd):
    return (((off>>20)&1)<<31)|(((off>>1)&0x3ff)<<21)|(((off>>11)&1)<<20)|(((off>>12)&0xff)<<12)|(rd<<7)|0x6f

ALU = {ast.Add:(0,0), ast.Sub:(0x20,0), ast.BitOr:(0,6), ast.BitAnd:(0,7), ast.BitXor:(0,4),
       ast.LShift:(0,1), ast.RShift:(0,5)}

class Fn:
    def __init__(self, node, consts, labels):
        self.n, self.consts, self.labels = node, consts, labels
        self.code, self.fix, self.lab = [], [], {}
        self.nlab = 0
        self.locals = {}      # name -> (offset, words)
        self.pool = list(T)
        off = 0
        def add(name, words=1):
            nonlocal off
            if name not in self.locals:
                self.locals[name] = (off, words); off += 4 * words
        for a in node.args.args: add(a.arg)
        for s in ast.walk(node):
            if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name):
                add(s.targets[0].id, len(s.value.elts) if isinstance(s.value, ast.Tuple) else 1)
            elif isinstance(s, (ast.For,)): add(s.target.id)
            elif isinstance(s, ast.AugAssign): add(s.target.id)
        self.frame = (off + 4 + 15) & ~15
        # prologue
        self.emit(I(-self.frame, SP, 0, SP, 0x13))
        self.emit(S(self.frame-4, RA, SP, 2))
        for i, a in enumerate(node.args.args):
            self.emit(S(self.locals[a.arg][0], A[i], SP, 2))
        self.body(node.body)
        # epilogue
        self.emit(I(self.frame-4, SP, 2, RA, 0x03))
        self.emit(I(self.frame, SP, 0, SP, 0x13))
        self.emit(I(0, RA, 0, X0, 0x67))                 # ret

    def emit(self, w): self.code.append(w)
    def label(self): self.nlab += 1; return self.nlab
    def place(self, l): self.lab[l] = len(self.code)
    def jump(self, l, rd=X0): self.fix.append((len(self.code), l, 'j', rd)); self.emit(0)
    def branch(self, f3, rs1, rs2, l): self.fix.append((len(self.code), l, 'b', (f3, rs1, rs2))); self.emit(0)

    def alloc(self): return self.pool.pop(0)
    def free(self, r): self.pool.insert(0, r)

    def li(self, rd, v):
        v &= 0xffffffff
        sv = v - (1<<32) if v & 0x80000000 else v
        if -2048 <= sv < 2048: self.emit(I(sv, X0, 0, rd, 0x13)); return
        hi = (v + 0x800) >> 12; lo = v - ((hi << 12) & 0xffffffff)
        lo = lo - (1<<32) if lo & 0x80000000 else lo
        self.emit(U(hi, rd, 0x37))
        if lo: self.emit(I(lo, rd, 0, rd, 0x13))

    def const(self, n):
        if isinstance(n, ast.Constant) and isinstance(n.value, int): return int(n.value)
        try: return eval(compile(ast.Expression(n), '<c>', 'eval'), {}, dict(self.consts))
        except Exception: return None

    def gen(self, n, rd):
        c = self.const(n)
        if isinstance(c, int): self.li(rd, c); return
        if isinstance(n, ast.Name) and n.id in self.locals:
            self.emit(I(self.locals[n.id][0], SP, 2, rd, 0x03)); return
        if isinstance(n, ast.BinOp):
            self.gen(n.left, rd); r = self.alloc(); self.gen(n.right, r)
            f7, f3 = ALU[type(n.op)]; self.emit(R(f7, r, rd, f3, rd, 0x33)); self.free(r); return
        if isinstance(n, ast.Subscript) and n.value.id in self.locals:
            off = self.locals[n.value.id][0]
            r = self.alloc(); self.gen(n.slice, r)
            self.emit(I(2, r, 1, r, 0x13))                 # slli r,r,2
            self.emit(R(0, SP, r, 0, r, 0x33))             # add r,r,sp
            self.emit(I(off, r, 2, rd, 0x03)); self.free(r); return
        raise SystemExit('Khong ho tro bieu thuc: ' + ast.dump(n)[:90])

    def jump_if_false(self, n, l):
        if isinstance(n, ast.Compare):
            a, b = self.alloc(), self.alloc()
            self.gen(n.left, a); self.gen(n.comparators[0], b)
            t = type(n.ops[0])      # nhay khi DIEU KIEN SAI
            if t is ast.Eq: self.branch(1, a, b, l)         # bne
            elif t is ast.NotEq: self.branch(0, a, b, l)    # beq
            elif t is ast.Lt: self.branch(7, a, b, l)       # bgeu
            elif t is ast.Gt: self.branch(7, b, a, l)       # bgeu b,a  (a<=b)
            else: raise SystemExit('So sanh chua ho tro')
            self.free(b); self.free(a); return
        r = self.alloc(); self.gen(n, r); self.branch(0, r, X0, l); self.free(r)   # beq r,x0

    def body(self, stmts):
        for n in stmts: self.stmt(n)

    def stmt(self, n):
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant): return
        if isinstance(n, ast.Pass): self.emit(0x00000013); return          # nop
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            for i, a in enumerate(n.value.args): self.gen(a, A[i])
            self.fix.append((len(self.code), n.value.func.id, 'call', None)); self.emit(0); return
        if isinstance(n, ast.AugAssign):
            off = self.locals[n.target.id][0]; r, s = self.alloc(), self.alloc()
            self.emit(I(off, SP, 2, r, 0x03)); self.gen(n.value, s)
            f7, f3 = ALU[type(n.op)]; self.emit(R(f7, s, r, f3, r, 0x33))
            self.emit(S(off, r, SP, 2)); self.free(s); self.free(r); return
        if isinstance(n, ast.Assign):
            t = n.targets[0]
            if isinstance(t, ast.Subscript) and t.value.id == 'mem32':
                a, b = self.alloc(), self.alloc(); self.gen(t.slice, a); self.gen(n.value, b)
                self.emit(S(0, b, a, 2)); self.free(b); self.free(a); return
            off = self.locals[t.id][0]; r = self.alloc()
            if isinstance(n.value, ast.Tuple):
                for k, e in enumerate(n.value.elts):
                    self.gen(e, r); self.emit(S(off + 4*k, r, SP, 2))
            else:
                self.gen(n.value, r); self.emit(S(off, r, SP, 2))
            self.free(r); return
        if isinstance(n, ast.If):
            le, lend = self.label(), self.label()
            self.jump_if_false(n.test, le); self.body(n.body)
            if n.orelse: self.jump(lend)
            self.place(le)
            if n.orelse: self.body(n.orelse); self.place(lend)
            return
        if isinstance(n, ast.While):
            top, end = self.label(), self.label(); self.place(top)
            if not (isinstance(n.test, ast.Constant) and n.test.value):
                self.jump_if_false(n.test, end)
            self.body(n.body); self.jump(top); self.place(end); return
        if isinstance(n, ast.For):
            a = n.iter.args; lo, hi = ((ast.Constant(0), a[0]) if len(a) == 1 else (a[0], a[1]))
            off = self.locals[n.target.id][0]; top, end = self.label(), self.label()
            r = self.alloc(); self.gen(lo, r); self.emit(S(off, r, SP, 2)); self.free(r)
            self.place(top)
            r, s = self.alloc(), self.alloc()
            self.emit(I(off, SP, 2, r, 0x03)); self.gen(hi, s); self.branch(7, r, s, end)   # bgeu
            self.free(s); self.free(r)
            self.body(n.body)
            r = self.alloc(); self.emit(I(off, SP, 2, r, 0x03)); self.emit(I(1, r, 0, r, 0x13))
            self.emit(S(off, r, SP, 2)); self.free(r); self.jump(top); self.place(end); return
        if isinstance(n, ast.Return): self.emit(I(0, X0, 0, X0, 0x13)); return
        raise SystemExit('Khong ho tro lenh: ' + ast.dump(n)[:90])

def compile_py(paths):
    if isinstance(paths, str): paths = [paths]
    consts, funcs, seen = {}, [], {}
    for path in paths:
        tree = ast.parse(open(path).read())
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                name = n.targets[0].id
                if name in consts: raise SystemExit(f'{path}: hang so "{name}" bi trung')
                consts[name] = eval(compile(ast.Expression(n.value), '<c>', 'eval'), {}, dict(consts))
            elif isinstance(n, ast.FunctionDef):
                if n.name in seen: raise SystemExit(f'{path}: ham "{n.name}" bi trung voi {seen[n.name]}')
                seen[n.name] = path; funcs.append(n)
    if 'main' not in [f.name for f in funcs]: raise SystemExit('Thieu ham main()')
    entry = len(STARTUP)
    image = [None, None]                       # jal ra,main ; jal x0,0
    addr = {}
    compiled = []
    pos = entry + 8
    for f in funcs:
        fn = Fn(f, consts, None); addr[f.name] = pos; compiled.append((fn, pos)); pos += 4 * len(fn.code)
    words = list(struct.unpack('<%dI' % (entry // 4), STARTUP + b'\0\0')) if False else None
    out = bytearray(STARTUP)
    def put(w): out.extend(struct.pack('<I', w & 0xffffffff))
    put(J(addr['main'] - entry, RA)); put(J(0, X0))
    for fn, base in compiled:
        for i, w in enumerate(fn.code):
            here = base + 4 * i
            for (idx, l, kind, extra) in fn.fix:
                if idx != i: continue
                if kind == 'call': w = J(addr[l] - here, RA)
                else:
                    off = base + 4 * fn.lab[l] - here
                    w = J(off, extra) if kind == 'j' else B(off, extra[2], extra[1], extra[0])
            put(w)
    return bytes(out)
if __name__ == '__main__':
    args = sys.argv[1:]
    if not args: sys.exit(__doc__)
    outp = 'led_blink.bin'
    if '-o' in args:
        i = args.index('-o'); outp = args[i + 1]; args = args[:i] + args[i + 2:]
    data = compile_py(args); open(outp, 'wb').write(data)
    print(f'{" + ".join(args)} -> {outp}: {len(data)} byte')