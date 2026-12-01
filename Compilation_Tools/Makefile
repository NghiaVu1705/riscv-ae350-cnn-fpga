# Makefile - bien dich file .py thanh .bin cho Gowin AE350 bang py2bin.py
#
#   make                   dich tat ca file .py trong thu muc (tru py2bin.py) -> out/*.bin
#   make led_blink         dich rieng led_blink.py -> out/led_blink.bin
#   make FILE=abc.py       dich file bat ky (duong dan nao cung duoc) -> out/abc.bin
#   make check             in kich thuoc + sha256 cua cac .bin
#   make clean             xoa thu muc out/
#   make help
#   make app_log | app_link   ghep thu vien + ung dung trong handoff_runtime_tools/firmware_py
#   (chay trong Compilation_Tools; chuong trinh thu board dat trong bringup/; PYTHON=python neu khong co python3)
#   make bundle FILES="a.py b.py" NAME=app   gop nhieu file -> out/app.bin
# cách dùng
# make led_blink                                   # 1 file trong thư mục
# make FILE=test/abc.py                            # 1 file ở đường dẫn bất kỳ
# make bundle FILES="a.py b.py" NAME=app             # nhiều file -> out/app.bin


PYTHON ?= python3
OUT    ?= out
TOOL   := py2bin.py
FW     := ../handoff_runtime_tools/firmware_py

# chuong trinh thu board nam trong bringup/: make led_blink van chay nhu cu
vpath %.py bringup

ifdef FILE
SRCS := $(FILE)
else
SRCS := $(filter-out $(TOOL),$(wildcard bringup/*.py))
endif
BINS := $(patsubst %.py,$(OUT)/%.bin,$(notdir $(SRCS)))

.PHONY: all check clean help bundle app_log app_link app_ocr app_m2 app_m3 app_bench main_lpr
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

# ung dung ghep thu vien (chay trong Compilation_Tools):
#   make app_log   -> out/app_log.bin    (uart_proto.py + app_log.py)
#   make app_link  -> out/app_link.bin   (uart_proto.py + app_link.py)
app_log app_link: | $(OUT)
	$(PYTHON) $(TOOL) $(FW)/uart_proto.py $(FW)/$@.py -o $(OUT)/$@.bin

app_ocr: | $(OUT)
	$(PYTHON) $(TOOL) $(FW)/uart_proto.py $(FW)/post_ops.py $(FW)/app_ocr.py -o $(OUT)/app_ocr.bin

app_m2: | $(OUT)
	$(PYTHON) $(TOOL) $(FW)/uart_proto.py $(FW)/img_ops.py $(FW)/post_ops.py $(FW)/det_ops.py $(FW)/app_m2.py -o $(OUT)/app_m2.bin

app_m3: | $(OUT)
	$(PYTHON) $(TOOL) $(FW)/uart_proto.py $(FW)/cnn_runtime.py $(FW)/app_m3.py -o $(OUT)/app_m3.bin

app_bench: | $(OUT)
	$(PYTHON) $(TOOL) $(FW)/uart_proto.py $(FW)/app_bench.py -o $(OUT)/app_bench.bin

main_lpr: | $(OUT)
	$(PYTHON) $(TOOL) $(FW)/uart_proto.py $(FW)/img_ops.py $(FW)/post_ops.py $(FW)/det_ops.py $(FW)/cnn_runtime.py $(FW)/main_lpr.py -o $(OUT)/main_lpr.bin

# make ten_file  (khong can duoi .py)
%: %.py
	@$(MAKE) --no-print-directory $(OUT)/$@.bin

$(OUT):
	mkdir -p $(OUT)

check:
	@for f in $(OUT)/*.bin; do [ -f "$$f" ] && echo "$$f  $$(stat -c %s $$f) byte" && sha256sum $$f; done; true

clean:
	rm -rf $(OUT)

help:
	@sed -n '1,12p' Makefile