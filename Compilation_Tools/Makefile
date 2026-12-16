# Makefile - bien dich file .py thanh .bin cho Gowin AE350 bang py2bin.py
#
#   make                   dich tat ca file .py trong thu muc (tru py2bin.py) -> out/*.bin
#   make led_blink         dich rieng led_blink.py -> out/led_blink.bin
#   make FILE=abc.py       dich file bat ky (duong dan nao cung duoc) -> out/abc.bin
#   make check             in kich thuoc + sha256 cua cac .bin
#   make clean             xoa thu muc out/
#   make help
#   make bundle FILES="a.py b.py" NAME=app   gop nhieu file -> out/app.bin
# cách dùng
# make led_blink                                   # 1 file trong thư mục
# make FILE=test/abc.py                            # 1 file ở đường dẫn bất kỳ
# make bundle FILES="a.py b.py" NAME=app             # nhiều file -> out/app.bin


PYTHON ?= python3
OUT    ?= out
TOOL   := py2bin.py

ifdef FILE
SRCS := $(FILE)
else
SRCS := $(filter-out $(TOOL) sim_rv32.py board_capture.py,$(wildcard *.py))
endif
BINS := $(patsubst %.py,$(OUT)/%.bin,$(notdir $(SRCS)))

.PHONY: all check clean help bundle
all: $(BINS)

# quy tac chung: x.py -> out/x.bin
$(OUT)/%.bin: %.py $(TOOL) | $(OUT)
	$(PYTHON) $(TOOL) $< -o $@
# make bundle FILES="a.py b.py" NAME=app  ->  out/app.bin
bundle: | $(OUT)
	$(PYTHON) $(TOOL) $(FILES) -o $(OUT)/$(NAME).bin

# khi dung FILE=duong/dan/abc.py thi tim file nguon theo duong dan do
ifdef FILE
$(OUT)/$(notdir $(basename $(FILE))).bin: $(FILE) $(TOOL) | $(OUT)
	$(PYTHON) $(TOOL) $< -o $@
endif

# make ten_file  (khong can duoi .py)
%: %.py
	@$(MAKE) --no-print-directory $(OUT)/$@.bin

$(OUT):
	mkdir -p $(OUT)

check:
	@for f in $(OUT)/*.bin; do [ -f "$$f" ] && echo "$$f  $$(wc -c < $$f | tr -d ' ') byte" && shasum -a 256 "$$f"; done; true

clean:
	rm -rf $(OUT)

help:
	@sed -n '1,9p' Makefile
