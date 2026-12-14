# Gói Release Nạp Nhanh Lên Board (`CheckSum: 0xC766`)

Thư mục này lưu sẵn bộ sản phẩm nhị phân **đã đóng timing 100% (`0 / 71.232` vi phạm setup/hold)** và khớp **100% Bit-Exact**, giúp bất kỳ thành viên nào clone repo về máy Windows/macOS/Linux đều có thể **nạp thẳng lên board Sipeed Tang Mega 138K Pro bằng Gowin Programmer** mà không cần cài license Gowin EDA hay `riscv64-elf-gcc`.

## 1. Giải nén Bitstream FPGA (`.fs`)

File `.fs` dạng ASCII (`42,3 MB`) được nén gzip còn `1,57 MB`. Trước khi mở Gowin Programmer, chạy 1 lệnh:

```bash
python3 ae350_customized_demo/release/unpack_bitstream.py
# (hoặc dùng 7-Zip / WinRAR / gunzip -k ae350_customized_demo.fs.gz trên Windows)
```

Script tự động giải nén ra cả `ae350_customized_demo/release/ae350_customized_demo.fs` lẫn `ae350_customized_demo/impl/pnr/ae350_customized_demo.fs` và đối chiếu `SHA-256`.

## 2. Bảng 3 Phân Vùng SPI Flash 16 MB (`W25Q128`)

| Thứ tự | Start Address | Operation trên Gowin Programmer | Tệp nạp | Kích thước | Checksum / Vai trò |
|:---:|---|---|---|---:|---|
| **1** | **`0x000000`** | `exFlash Erase,Program Arora V` | `ae350_customized_demo/release/ae350_customized_demo.fs` | `42.197.765 B` | `UserCode / CheckSum = 0xC766` (SoC AE350 + CNN 16×9 PE + 720p60 DDR3 VFB + 4-phase CDC + OV5640 `0x3821=0x07` + Dual-HDMI OSD) |
| **2** | **`0x600000`** | `exFlash C Bin Erase,Program,Verify Arora V` | `ae350_customized_demo/release/lpr_ae350_app.bin` *(Python→RV32IM)*<br>*(hoặc `lpr_firmware_c.bin` — C bare-metal)* | `40.524 B`<br>*(`13.932 B`)* | Firmware XIP `@ 0x8000_0000` (Standalone Cam→HDMI + HIL UART2 + Terminal Log `115200 8N1`) |
| **3** | **`0x700000`** | `exFlash C Bin Erase,Program,Verify Arora V` | `Data/Models/lpr_weights.bin` | `222.848 B` | Ảnh trọng số kép `LPRW v1.0` (`PlateNet-T+` + `PlateOCR_CTC`) |

> Sau khi nạp đủ 3 phân vùng, **rút cáp/bật lại nguồn** (power-cycle), mở Terminal Serial (`115200 8N1`) trên cổng USB-C `JTAG|UART` (`P15/N16`): nhấn `s` để xem trạng thái phần cứng (`drop`, `uf`), nhấn `0`/`1`/`2` để chuyển chế độ lọc nét 3×3 (`native` / `1/8` / `1/4`), nhấn `t` để bật/tắt bảng sọc màu kiểm tra HDMI (`TPG`).
>
> **Lưu ý khi cập nhật sửa lỗi RTL (`lpr_ddr_vfb.v` / `gw_ahb_ddr3.v`):** Chạy `make fpga` trên Terminal máy có license Gowin EDA để tổng hợp lại `.fs` mới (script `build_fpga.sh` tự động cập nhật `release/ae350_customized_demo.fs.gz`, `SHA256SUMS` và chép sang `~/Desktop/Nap_Board_LPR_AE350/1_0x000000_ae350_customized_demo.fs`), sau đó nạp lại phân vùng `0x000000` và `0x600000`.
