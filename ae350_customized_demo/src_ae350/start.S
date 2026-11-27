/*
 * Minimal RISC-V machine-mode startup for Gowin AE350 (BUILD_XIP style).
 * Reset vector is 0x80000000 (CPU view of SPI Flash; image sits at
 * flash offset 0x600000 — programmed by "exFlash C Bin Erase, Program").
 */

/* Andes V5 CSRs (numeric: vanilla binutils has no Andes CSR names) */
.equ CSR_MICM_CFG,   0xFC0  /* micm_cfg: [14:12] ILMB != 0 -> ILM present */
.equ CSR_MDCM_CFG,   0xFC1  /* mdcm_cfg: [14:12] DLMB != 0 -> DLM present */
.equ CSR_MILMB,      0x7C0  /* milmb: ILM base, bit0 = IEN */
.equ CSR_MDLMB,      0x7C1  /* mdlmb: DLM base, bit0 = IEN */
.equ CSR_MCACHE_CTL, 0x7CA  /* mcache_ctl: bit0 IC_EN, bit1 DC_EN (reset 0) */

    .section .text.init, "ax", @progbits
    .globl  _start
    .type   _start, @function
_start:
    /* Disable interrupts during init */
    csrci   mstatus, 0x8

    /*
     * Enable I-cache (off at reset per MUG1029 Table 6-3). Without it,
     * XIP fetches every instruction over SPI flash — orders of magnitude
     * too slow for visible LED timing.
     */
    csrsi   CSR_MCACHE_CTL, 0x1

    /*
     * Enable ILM/DLM local memories. DLM enable state at reset is not
     * guaranteed, and stack/.data/.bss live in DLM (0xA0200000) — so this
     * must run before any RAM access. Skipped if the core reports none.
     */
    csrr    t0, CSR_MICM_CFG
    srli    t0, t0, 12
    andi    t0, t0, 0x7
    beqz    t0, 1f
    li      t0, 0xA0000001          /* ILM base | IEN */
    csrw    CSR_MILMB, t0
1:
    csrr    t0, CSR_MDCM_CFG
    srli    t0, t0, 12
    andi    t0, t0, 0x7
    beqz    t0, 2f
    li      t0, 0xA0200001          /* DLM base | IEN */
    csrw    CSR_MDLMB, t0
2:

    /* Global pointer (optional; keep linker happy) */
    .option push
    .option norelax
    la      gp, __global_pointer$
    .option pop

    /* Stack in DLM (DTCM) */
    la      sp, _stack_top

    /* Clear BSS: _sbss .. _ebss */
    la      t0, _sbss
    la      t1, _ebss
3:
    bgeu    t0, t1, 4f
    sw      zero, 0(t0)
    addi    t0, t0, 4
    j       3b
4:

    /* Copy .data from Flash load address to DLM if needed */
    la      t0, _sdata
    la      t1, _edata
    la      t2, _sidata
5:
    bgeu    t0, t1, 6f
    lw      t3, 0(t2)
    sw      t3, 0(t0)
    addi    t0, t0, 4
    addi    t2, t2, 4
    j       5b
6:

    call    main

    /* Halt if main returns */
7:
    j       7b

    .size   _start, .-_start
