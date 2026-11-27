# Bare-metal LED blink for Gowin RiscV_AE350_SOC (Tang Mega 138K Pro)
# Requires: riscv64-elf-gcc (Homebrew) or riscv-none-elf-gcc (xPack)

TARGET   ?= led_blink
BUILD    := build

# Prefer common tool prefixes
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

# Andes A25 class core: RV32IMAFDC; use imac if F/D multilib missing
# zicsr required by modern binutils for CSR instructions (csrci, etc.)
MARCH   ?= rv32imac_zicsr
MABI    ?= ilp32

CFLAGS  := -march=$(MARCH) -mabi=$(MABI) -mcmodel=medany \
           -Os -g3 -ffunction-sections -fdata-sections \
           -fno-builtin -fno-common -Wall -Wextra \
           -nostdlib -ffreestanding
ASFLAGS := $(CFLAGS)
LDFLAGS := -T link.ld -nostdlib -Wl,--gc-sections -Wl,-Map=$(BUILD)/$(TARGET).map

SRCS    := start.S main.c
OBJS    := $(addprefix $(BUILD)/,$(SRCS:.c=.o))
OBJS    := $(OBJS:.S=.o)

.PHONY: all clean disasm info

all: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).bin $(BUILD)/$(TARGET).hex info

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: %.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.S | $(BUILD)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJS) link.ld
	$(CC) $(CFLAGS) $(OBJS) $(LDFLAGS) -o $@
	$(SIZE) $@

$(BUILD)/$(TARGET).bin: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $@

# Intel HEX for Gowin Programmer / some flash tools
$(BUILD)/$(TARGET).hex: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O ihex $< $@

disasm: $(BUILD)/$(TARGET).elf
	$(OBJDUMP) -d -S $< > $(BUILD)/$(TARGET).dis
	@echo "Wrote $(BUILD)/$(TARGET).dis"

info: $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).bin
	@echo ""
	@echo "=== Build outputs ==="
	@ls -la $(BUILD)/$(TARGET).elf $(BUILD)/$(TARGET).bin $(BUILD)/$(TARGET).hex
	@echo "Flash base (VMA): 0x80000000  (XIP / SPI Flash instruction)"
	@echo "Data/stack (DLM): 0xA0200000"
	@echo "Program SPI Flash with: build/$(TARGET).bin  (exFlash C Bin, start address 0x600000)"

clean:
	rm -rf $(BUILD)
