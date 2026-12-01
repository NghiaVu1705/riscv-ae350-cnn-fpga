/*
 * Linker script: Gowin AE350 BUILD_XIP (flash execute, data in DLM)
 *
 * Flash/ROM instruction : 0x80000000  (SPI Flash memory-mapped;
 *                         CPU 0x80000000 <-> physical flash offset 0x600000)
 * DLM                   : 0xA0200000  (64 KiB in the AE350 hardcore;
 *                         only 8 KiB used here)
 *
 * Reset vector          : 0x80000000
 */
OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x80000000, LENGTH = 256K
    DLM   (rwx) : ORIGIN = 0xA0200000, LENGTH = 64K
}

SECTIONS
{
    .text : {
        KEEP(*(.text.init))
        *(.text .text.*)
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
        . = ALIGN(4);
        _etext = .;
    } > FLASH

    /* Initialized data: LMA in FLASH, VMA in DLM */
    .data : AT(_etext) {
        . = ALIGN(4);
        _sdata = .;
        *(.data .data.*)
        *(.sdata .sdata.*)
        . = ALIGN(4);
        _edata = .;
    } > DLM

    _sidata = LOADADDR(.data);

    .bss (NOLOAD) : {
        . = ALIGN(4);
        _sbss = .;
        *(.bss .bss.*)
        *(.sbss .sbss.*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > DLM

    /* Stack grows down from top of DLM */
    .stack (NOLOAD) : {
        . = ALIGN(16);
        _stack_bottom = .;
        . = ORIGIN(DLM) + LENGTH(DLM);
        _stack_top = .;
    } > DLM

    /* GP midpoint for small-data (norelax may ignore) */
    PROVIDE(__global_pointer$ = _sdata + 0x800);

    /DISCARD/ : {
        *(.comment)
        *(.note*)
        *(.eh_frame*)
    }
}
