# Bare-metal AE350 Firmware Makefile (Gowin RiscV_AE350_SOC on Tang Mega 138K Pro)
#   make                    -> builds build/lpr_firmware.bin (full LPR FPGA+CPU firmware)
#   make TARGET=led_blink   -> builds build/led_blink.bin (minimal LED bring-up demo)
#   make host-test          -> builds & runs native C bit-exact verification against Golden Model
#   make clean

TARGET   ?= lpr_firmware
BUILD    := build

ifneq ($(shell command -v riscv-none-elf-gcc 2>/dev/null),)
  CROSS := riscv-none-elf-
else ifneq ($(shell command -v riscv64-elf-gcc 2>/dev/null),)
  CROSS := riscv64-elf-
else ifneq ($(shell command -v riscv32-unknown-elf-gcc 2>/dev/null),)
  CROSS := riscv32-unknown-elf-
else
  CROSS := riscv64-elf-
endif

CC      := $(CROSS)gcc
OBJCOPY := $(CROSS)objcopy
OBJDUMP := $(CROSS)objdump
SIZE    := $(CROSS)size

MARCH   ?= rv32imac_zicsr
MABI    ?= ilp32

# Physical DDR starts at address zero; allow loads/stores through that address.
CFLAGS  := -march=$(MARCH) -mabi=$(MABI) -mcmodel=medany \
           -Os -g3 -ffunction-sections -fdata-sections \
           -fno-strict-aliasing -fno-builtin -fno-common -fno-delete-null-pointer-checks -Wall -Wextra \
           -nostdlib -ffreestanding
ASFLAGS := $(CFLAGS)
LDFLAGS := -T link.ld -nostdlib -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map
LDLIBS  := -lgcc

ifeq ($(TARGET),led_blink)
  SRCS := start.S main.c
else
  SRCS := start.S lpr_main.c lpr_core.c
endif

OBJS := $(addprefix $(BUILD)/,$(SRCS:.c=.o))
OBJS := $(OBJS:.S=.o)

.PHONY: all both clean disasm info host-test

all: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).bin $(BUILD)/$(TARGET).hex info

both:
	@$(MAKE) TARGET=lpr_firmware
	@$(MAKE) TARGET=led_blink

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: %.c ae350.h lpr_core.h lpr_luts.h Makefile | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.S | $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJS) link.ld
	$(CC) $(CFLAGS) $(OBJS) $(LDFLAGS) $(LDLIBS) -o $@
	$(SIZE) $@

$(BUILD)/$(TARGET).bin: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $@

$(BUILD)/$(TARGET).hex: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O ihex $< $@

disasm: $(BUILD)/$(TARGET).elf
	$(OBJDUMP) -d -S $< > $(BUILD)/$(TARGET).dis
	@echo "Wrote $(BUILD)/$(TARGET).dis"

host-test: | $(BUILD)
	cc -O2 -Wall -Wextra -I. host_verify.c lpr_core.c -o $(BUILD)/host_verify
	./$(BUILD)/host_verify ../../Data/Models
	./$(BUILD)/host_verify ../../Data/Models/live
	cc -O2 -Wall -Wextra -DHOST_TEST host_live.c lpr_core.c -o $(BUILD)/host_live
	./$(BUILD)/host_live

info: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).bin
	@echo "=== Build output: $(BUILD)/$(TARGET).bin (Flash @ 0x600000 -> XIP @ 0x80000000) ==="
	@ls -lh $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).bin $(BUILD)/$(TARGET).hex

clean:
	rm -rf $(BUILD)
