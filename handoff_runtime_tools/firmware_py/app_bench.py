# app_bench.py - do toc do doc bo nho (DDR3 vs DLM) de tim nut that co chai khi chay CNN tren CPU.
# Bien dich: python py2bin.py uart_proto.py app_bench.py -o out\app_bench.bin
# cmd 0x50 (khong payload) -> 0xD0: n(4) c_rong(4) c_ddr_tuan_tu(4) c_ddr_buoc64(4) c_dlm_cung_dia_chi(4)
DLM_TEST = 0xA0200400

def bench_empty(addr, n, stride):
    s = 0
    for i in range(n):
        s = s + (addr + i * stride)
    return s

def bench_load(addr, n, stride):
    s = 0
    for i in range(n):
        s = s + mem8s[addr + i * stride]
    return s

def main():
    uart_init()
    while True:
        if recv_packet(BUF) == 0:
            cmd = mem8[BUF]
            if cmd == 0x50:
                n = 32768
                t0 = mcycle()
                s = bench_empty(IMG, n, 1)
                c0 = mcycle() - t0
                t0 = mcycle()
                s = bench_load(IMG, n, 1)
                c1 = mcycle() - t0
                t0 = mcycle()
                s = bench_load(IMG, n, 64)
                c2 = mcycle() - t0
                t0 = mcycle()
                s = bench_load(DLM_TEST, n, 0)
                c3 = mcycle() - t0
                mem8[TXB] = 0xD0
                mem32[TXB + 4] = 20
                mem32[TXB + 8] = n
                mem32[TXB + 12] = c0
                mem32[TXB + 16] = c1
                mem32[TXB + 20] = c2
                mem32[TXB + 24] = c3
                send_packet(TXB)
            else:
                mem8[BUF] = cmd + 1
                send_packet(BUF)
        else:
            mem8[TXB] = 0xEE
            mem32[TXB + 4] = 0
            send_packet(TXB)
