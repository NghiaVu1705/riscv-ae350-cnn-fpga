# Top-Level Build & Verification Makefile — LPR on RISC-V AE350 + FPGA GW5AST-138B
PY := Software/Dataset/.venv/bin/python

.PHONY: help ai ai-export fpga fw fw-py fw-c sim-rtl sim-video sim-fw hil-sim verify-all clean

help:
	@echo "LPR RISC-V AE350 + FPGA GW5AST-138B — Cac muc tieu chinh:"
	@echo "  make ai          Huan luyen lai PlateNet-T+ & PlateOCR_CTC (PyTorch MPS)"
	@echo "  make ai-export   Luong tu INT8 + xuat lpr_weights.bin & vector vang RTL"
	@echo "  make sim-rtl     Mo phong Verilog RTL kiem chung 100% bit-exact 13 lop CNN"
	@echo "  make sim-video   Mo phong Camera OV5640 -> Async FIFO -> FB -> HDMI 720p60 OSD"
	@echo "  make fpga        Tong hop + Place & Route + tao Bitstream (.fs) bang Gowin gw_sh"
	@echo "  make fw          Bien dich ca Firmware Python (py2bin) va Firmware C (riscv64-elf-gcc)"
	@echo "  make sim-fw      Chay thu Firmware Python .bin tren trinh mo phong RV32IM + C host test"
	@echo "  make hil-sim     Chay kiem thu HIL 20 anh test_cam qua giao thuc UART2 mo phong"
	@echo "  make verify-all  Chay tron goi: fw + sim-rtl + sim-video + C host + RV32IM sim"

ai:
	cd Software/Dataset && .venv/bin/python -u train.py --model both

ai-export:
	cd Software/Dataset && .venv/bin/python -u export_int8.py

fpga:
	./ae350_customized_demo/build_fpga.sh

fw-py:
	$(MAKE) -C Compilation_Tools all

fw-c:
	$(MAKE) -C ae350_customized_demo/src_ae350 both

fw: fw-py fw-c

sim-rtl:
	@mkdir -p /tmp/lpr_rtl_verify
	iverilog -g2005 -Wall -o /tmp/lpr_rtl_verify/sim.vvp \
	  ae350_customized_demo/src/lpr_accel/lpr_cnn_pe_array.v \
	  ae350_customized_demo/src/lpr_accel/lpr_cnn_requant.v \
	  ae350_customized_demo/src/lpr_accel/lpr_cnn_mems.v \
	  ae350_customized_demo/src/lpr_accel/lpr_cnn_core.v \
	  ae350_customized_demo/src/lpr_accel/lpr_cnn_accel_top.v \
	  ae350_customized_demo/sim/tb_lpr_cnn_accel.v
	vvp /tmp/lpr_rtl_verify/sim.vvp +HEX_DIR=$(CURDIR)/Data/Models/rtl_hex

sim-video:
	@mkdir -p /tmp/lpr_vid_verify
	iverilog -g2005 -I ae350_customized_demo/src/video_hdmi/i2c_master -o /tmp/lpr_vid_verify/sim.vvp \
	  ae350_customized_demo/src/video_hdmi/i2c_master/i2c_master_defines.v \
	  ae350_customized_demo/src/video_hdmi/i2c_master/i2c_master_bit_ctrl.v \
	  ae350_customized_demo/src/video_hdmi/i2c_master/i2c_master_byte_ctrl.v \
	  ae350_customized_demo/src/video_hdmi/i2c_master/i2c_master_top.v \
	  ae350_customized_demo/src/video_hdmi/ov5640_cfg.v \
	  ae350_customized_demo/src/video_hdmi/lut_ov5640_rgb565_1280_720.v \
	  ae350_customized_demo/src/video_hdmi/lpr_video_fb.v \
	  ae350_customized_demo/src/video_hdmi/lpr_cam_capture.v \
	  ae350_customized_demo/src/video_hdmi/lpr_hdmi_osd.v \
	  ae350_customized_demo/sim/tb_video_hdmi.v
	vvp /tmp/lpr_vid_verify/sim.vvp

sim-fw: fw
	$(MAKE) -C ae350_customized_demo/src_ae350 host-test
	$(PY) Compilation_Tools/sim_rv32.py Compilation_Tools/out/lpr_ae350_app.bin

hil-sim: fw-py
	$(PY) Software/HIL/hil_uart_demo.py --sim --n 20

verify-all: fw sim-rtl sim-video
	$(MAKE) -C ae350_customized_demo/src_ae350 host-test
	$(PY) Compilation_Tools/sim_rv32.py Compilation_Tools/out/lpr_ae350_app.bin

clean:
	$(MAKE) -C Compilation_Tools clean
	$(MAKE) -C ae350_customized_demo/src_ae350 clean
	rm -rf /tmp/lpr_rtl_verify /tmp/lpr_synth_test
