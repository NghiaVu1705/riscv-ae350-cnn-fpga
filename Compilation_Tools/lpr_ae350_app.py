# =============================================================================
# lpr_ae350_app.py — Bare-metal LPR Firmware cho Gowin RISC-V AE350 (RV32IM)
# Biên dịch TRỰC TIẾP ra file nhị phân .bin bằng Compilation_Tools/py2bin.py
# (không qua C, không cần GCC/Zephyr), nạp vào SPI Flash @ 0x600000 (XIP @ 0x80000000).
#
# Chức năng đầy đủ (khớp 100% docs/MEMORY_MAP.md & docs/FPGA_MMIO_SPEC.md):
#   1. Driver UART2 (ATCUART100 @ 0xF0300000) + giao thức nhị phân CRC16:
#      [0xAA 0x55][cmd:1B][len:4B LE][payload...][crc16:2B LE]
#   2. Timer chu kỳ thực mcycle @ 800 MHz (rdcycle()) + GPIO LED status
#   3. Kiểm tra toàn vẹn DDR3 (256 KB write/readback @ 0x00100000)
#   4. Tiền xử lý ảnh số nguyên thuần: RGB565->Gray, resize 320x240->160x128,
#      crop ROI (+5% margin) -> resize 160x48 + zero-center (p ^ 0x80)
#   5. Điều khiển khối tăng tốc FPGA CNN 16x9 PE qua 64-bit AHB MMIO @ 0x40000000
#   6. Hậu xử lý thuần số nguyên: 256-entry LUT sigmoid/exp + NMS + CTC greedy decode
# =============================================================================

# ---- Bản đồ phần cứng AE350 (MUG1029 + FPGA_MMIO_SPEC.md) ----
DDR_IMG_320x240  = 0x00000000    # 76,800 B (320 x 240 x 1 gray)
DDR_WORK_BOXES   = 0x00020000    # Mảng box ứng viên & sau NMS (mỗi box 24 B)
DDR_RESP_BUF     = 0x00030000    # Bộ đệm gói phản hồi UART2 (4 KB)
DDR_TEST_BASE    = 0x00100000    # Vùng test 256 KB DDR3

CNN_BASE         = 0x01000000    # Khối tăng tốc CNN 16x9 PE (AHB Slave 1, bit 24)
CNN_REG_CTRL     = 0x01000000    # W: bit0=start, bit1=soft_rst
CNN_REG_STATUS   = 0x01000004    # R/W1C: bit0=busy, bit1=done, [31:16]=0xA350
CNN_REG_DESCBASE = 0x01000008    # R/W: lớp bắt đầu (0=Det, 6=OCR)
CNN_REG_NLAYER   = 0x0100000C    # R/W: số lớp (6=Det, 7=OCR)
CNN_REG_CYCLES   = 0x01000010    # R: số chu kỳ 50 MHz
CNN_REG_MACS     = 0x01000014    # R: tổng số phép MAC
CNN_REG_VERSION  = 0x01000018    # R: 0x01001009 (v1.0, 16x9 PE)
CNN_REG_SCRATCH  = 0x0100001C    # R/W: thanh ghi test bus
CNN_DESC_RAM     = 0x01010000    # 1 KB Layer Descriptor RAM
CNN_PING_RAM     = 0x01020000    # 64 KB Ping Fmap BSRAM
CNN_PONG_RAM     = 0x01030000    # 64 KB Pong Fmap BSRAM
CNN_WEIGHT_RAM   = 0x01040000    # 256 KB Weight + Q-Param BSRAM

# Bộ thu Camera OV5640 PMOD1+PMOD2 + Dual-HDMI 720p60 OSD (cùng bus AHB Slave 1)
VID_FB_BASE      = 0x01080000    # 320x240 FB (đọc: Gray8 từ RGB332; ghi HIL: Gray8->RGB332)
VID_HD_FRAME     = 0x00E00000    # Pinned read-only 1280x720 RGB565 aperture
VID_SNAPSHOT     = 0x010A0080    # [31:16]=0x4844; write request/read ACK at bit 0
VID_SHARP        = 0x010A0084    # [31:16]=0x5348; profiles 0..2
VID_CTRL         = 0x010A0000    # b0=cam_freeze, b1=hil_fb_mode, b2=osd_en, b3=tpg_en
VID_STATUS       = 0x010A0004    # b0=i2c_done, b1=i2c_err, b2=tmds_lock, b3=cam_act, [15:8]=fcnt
VID_OSD_NBOX     = 0x010A0008    # [2:0] số biển hiển thị (0..4)
VID_OSD_STATS    = 0x010A000C    # thống kê ms / fps
VID_OSD_SLOT0    = 0x010A0010    # 4 slot, bước 0x1C (28 B): x0/y0, x1/y1, sc/len, txt[12]

# Ảnh lpr_weights.bin tùy chọn nạp sẵn trong SPI Flash @ 0x700000 (CPU XIP 0x80100000)
FLASH_LPRW_BASE  = 0x80100000
LPRW_MAGIC       = 0x5752504C    # "LPRW" little-endian
DDR_STATE_WREADY = 0x0002FF00    # Cờ weights_ready trong DDR3 (0/1)
DDR_STATE_HD_RUNS = 0x0002FF0C   # Advances only when a newly pinned frame is inferred
DDR_STATE_HDSEQ  = 0x0002FF08    # Last inferred complete frame, 256 at startup
DDR_STATE_FCNT   = 0x0002FF04    # frame_cnt camera đã xử lý gần nhất
DDR_STATE_FBSRAM = 0x0002FF10    # 1 = ép hiển thị & suy luận trên 40-BSRAM 320x240
DDR_STATE_TPG    = 0x0002FF14    # 1 = bật bảng màu Test Pattern Generator trên HDMI
DDR_STATE_VOTE   = 0x0002FF18    # 1 = bật bộ lọc bỏ phiếu đa số ổn định biển số
DDR_STATE_SCNT   = 0x0002FF1C    # số frame hiện có trong cửa sổ bỏ phiếu (0..7)
DDR_STATE_SPOS   = 0x0002FF20    # vị trí vòng ghi tiếp theo (0..6)
DDR_STAB_RING    = 0x0002F800    # 7 slot x 20 B + scratch peak offsets

UART2_BASE       = 0xF0300000    # ATCUART100 (TXD=P15, RXD=N16 trên BL616 USB-C)
UART_RBR_THR     = 0xF0300020    # DLAB=0: RBR/THR · DLAB=1: DLL
UART_IER_DLM     = 0xF0300024    # DLAB=0: IER     · DLAB=1: DLM
UART_FCR         = 0xF0300028    # FIFO control
UART_LCR         = 0xF030002C    # Line control
UART_MCR         = 0xF0300030    # Modem control
UART_LSR         = 0xF0300034    # Line status (bit0=DR, bit5=THRE)
UART_DIV_115200  = 27            # GW5AST AE350 UART2 APB_CLK=50 MHz: 50e6/(16*27)=115741 (0.47%)

GPIO_BASE        = 0xF0700000
GPIO_DIR         = 0xF0700028
GPIO_DOUTCLEAR   = 0xF070002C
GPIO_DOUTSET     = 0xF0700030
LED_ALL          = 0x0F

# Mã lệnh giao thức nhị phân PC <-> AE350
CMD_PING         = 0x01
CMD_DDR_TEST     = 0x02
CMD_LOAD_DESC    = 0x03
CMD_LOAD_WEIGHTS = 0x04
CMD_RUN_LPR      = 0x05
CMD_CRC_MEM      = 0x06
CMD_RUN_CNN_RAW  = 0x07

# Tham số giải mã mô hình (khớp Data/Models/int8_export_report.json: det_L5 s_y = 0.086936)
DET_DESC_BASE    = 0
DET_N_LAYERS     = 6
OCR_DESC_BASE    = 6
OCR_N_LAYERS     = 7
DET_LOGIT_THR    = 3             # sigmoid(3 * 0.086936) = 0.565 >= 0.55
CTC_BLANK        = 31
MAX_DETS         = 8

# Bảng chữ cái 31 ký tự biển số VN (đặt trong Flash .rodata)
ALPHABET = b"0123456789ABCDEFGHKLMNPRSTUVXYZ"

CRC16_LUT = (
    0x0000, 0x1021, 0x2042, 0x3063, 0x4084, 0x50A5, 0x60C6, 0x70E7, 0x8108, 0x9129, 0xA14A, 0xB16B, 0xC18C, 0xD1AD, 0xE1CE, 0xF1EF,
    0x1231, 0x0210, 0x3273, 0x2252, 0x52B5, 0x4294, 0x72F7, 0x62D6, 0x9339, 0x8318, 0xB37B, 0xA35A, 0xD3BD, 0xC39C, 0xF3FF, 0xE3DE,
    0x2462, 0x3443, 0x0420, 0x1401, 0x64E6, 0x74C7, 0x44A4, 0x5485, 0xA56A, 0xB54B, 0x8528, 0x9509, 0xE5EE, 0xF5CF, 0xC5AC, 0xD58D,
    0x3653, 0x2672, 0x1611, 0x0630, 0x76D7, 0x66F6, 0x5695, 0x46B4, 0xB75B, 0xA77A, 0x9719, 0x8738, 0xF7DF, 0xE7FE, 0xD79D, 0xC7BC,
    0x48C4, 0x58E5, 0x6886, 0x78A7, 0x0840, 0x1861, 0x2802, 0x3823, 0xC9CC, 0xD9ED, 0xE98E, 0xF9AF, 0x8948, 0x9969, 0xA90A, 0xB92B,
    0x5AF5, 0x4AD4, 0x7AB7, 0x6A96, 0x1A71, 0x0A50, 0x3A33, 0x2A12, 0xDBFD, 0xCBDC, 0xFBBF, 0xEB9E, 0x9B79, 0x8B58, 0xBB3B, 0xAB1A,
    0x6CA6, 0x7C87, 0x4CE4, 0x5CC5, 0x2C22, 0x3C03, 0x0C60, 0x1C41, 0xEDAE, 0xFD8F, 0xCDEC, 0xDDCD, 0xAD2A, 0xBD0B, 0x8D68, 0x9D49,
    0x7E97, 0x6EB6, 0x5ED5, 0x4EF4, 0x3E13, 0x2E32, 0x1E51, 0x0E70, 0xFF9F, 0xEFBE, 0xDFDD, 0xCFFC, 0xBF1B, 0xAF3A, 0x9F59, 0x8F78,
    0x9188, 0x81A9, 0xB1CA, 0xA1EB, 0xD10C, 0xC12D, 0xF14E, 0xE16F, 0x1080, 0x00A1, 0x30C2, 0x20E3, 0x5004, 0x4025, 0x7046, 0x6067,
    0x83B9, 0x9398, 0xA3FB, 0xB3DA, 0xC33D, 0xD31C, 0xE37F, 0xF35E, 0x02B1, 0x1290, 0x22F3, 0x32D2, 0x4235, 0x5214, 0x6277, 0x7256,
    0xB5EA, 0xA5CB, 0x95A8, 0x8589, 0xF56E, 0xE54F, 0xD52C, 0xC50D, 0x34E2, 0x24C3, 0x14A0, 0x0481, 0x7466, 0x6447, 0x5424, 0x4405,
    0xA7DB, 0xB7FA, 0x8799, 0x97B8, 0xE75F, 0xF77E, 0xC71D, 0xD73C, 0x26D3, 0x36F2, 0x0691, 0x16B0, 0x6657, 0x7676, 0x4615, 0x5634,
    0xD94C, 0xC96D, 0xF90E, 0xE92F, 0x99C8, 0x89E9, 0xB98A, 0xA9AB, 0x5844, 0x4865, 0x7806, 0x6827, 0x18C0, 0x08E1, 0x3882, 0x28A3,
    0xCB7D, 0xDB5C, 0xEB3F, 0xFB1E, 0x8BF9, 0x9BD8, 0xABBB, 0xBB9A, 0x4A75, 0x5A54, 0x6A37, 0x7A16, 0x0AF1, 0x1AD0, 0x2AB3, 0x3A92,
    0xFD2E, 0xED0F, 0xDD6C, 0xCD4D, 0xBDAA, 0xAD8B, 0x9DE8, 0x8DC9, 0x7C26, 0x6C07, 0x5C64, 0x4C45, 0x3CA2, 0x2C83, 0x1CE0, 0x0CC1,
    0xEF1F, 0xFF3E, 0xCF5D, 0xDF7C, 0xAF9B, 0xBFBA, 0x8FD9, 0x9FF8, 0x6E17, 0x7E36, 0x4E55, 0x5E74, 0x2E93, 0x3EB2, 0x0ED1, 0x1EF0,
)

# Bảng tra 256 phần tử cho PlateNet-T+ (s_y = 0.086936, index = int8 + 128):
#   SIG_LUT[q+128] = round(255 * sigmoid(q * 0.086936))   [uint8: 0..255]
#   EXW_LUT[q+128] = round(32  * exp(clamp(q*0.086936, -3, 3))) [int32 trong .rodata]
#   EXH_LUT[q+128] = round(12  * exp(clamp(q*0.086936, -3, 3))) [int32 trong .rodata]
SIG_LUT = (
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 9, 10, 11, 12, 13,
    14, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 35, 38, 41, 44, 48,
    51, 55, 59, 63, 68, 72, 77, 82, 87, 92, 98, 103, 109, 114, 120, 125,
    128, 133, 139, 144, 150, 155, 161, 166, 171, 176, 181, 186, 190, 194, 198, 202,
    206, 209, 212, 216, 219, 221, 224, 226, 228, 230, 232, 234, 236, 237, 239, 240,
    241, 242, 243, 244, 245, 246, 247, 247, 248, 248, 249, 249, 250, 250, 251, 251,
    251, 252, 252, 252, 252, 253, 253, 253, 253, 253, 254, 254, 254, 254, 254, 254,
    254, 254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
)

# exp_w = round(32 * exp(clamp(q*0.086936, -3, 3))) — lưu mảng int32 (.rodata)
EXW_LUT = (
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7,
    8, 9, 10, 10, 11, 12, 13, 15, 16, 17, 19, 21, 23, 25, 27, 29,
    32, 35, 38, 42, 45, 49, 54, 59, 64, 70, 76, 83, 91, 99, 108, 118,
    129, 140, 153, 167, 182, 199, 217, 237, 258, 282, 307, 335, 366, 399, 435, 475,
    518, 565, 616, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643,
    643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643,
    643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643,
    643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643,
    643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643,
    643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643, 643,
)

# exp_h = round(12 * exp(clamp(q*0.086936, -3, 3))) — lưu mảng int32 (.rodata)
EXH_LUT = (
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3,
    3, 3, 4, 4, 4, 5, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11,
    12, 13, 14, 16, 17, 19, 20, 22, 24, 26, 29, 31, 34, 37, 40, 44,
    48, 53, 57, 63, 68, 75, 81, 89, 97, 106, 115, 126, 137, 150, 163, 178,
    194, 212, 231, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241,
    241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241,
    241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241,
    241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241,
    241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241,
    241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241, 241,
)


# =============================================================================
# 1. GPIO & UART2 (ATCUART100) + CRC16-CCITT
# =============================================================================
def gpio_init():
    mem32[GPIO_DIR] = LED_ALL
    mem32[GPIO_DOUTSET] = LED_ALL          # tắt hết LED (active-LOW)


def led_set(mask):
    mem32[GPIO_DOUTSET] = LED_ALL
    mem32[GPIO_DOUTCLEAR] = mask & LED_ALL


def uart_init():
    mem32[UART_LCR] = 0x83                 # DLAB=1, 8N1
    mem32[UART_RBR_THR] = UART_DIV_115200
    mem32[UART_IER_DLM] = 0
    mem32[UART_LCR] = 0x03                 # DLAB=0, 8N1
    mem32[UART_FCR] = 0x07                 # Enable + reset TX/RX FIFO
    mem32[UART_MCR] = 0x00


def uart_putc(ch):
    while (mem32[UART_LSR] & 0x20) == 0:
        pass
    mem32[UART_RBR_THR] = ch & 0xFF


def uart_puts(s_ptr):
    i = 0
    while True:
        c = mem8[s_ptr + i]
        if c == 0:
            break
        uart_putc(c)
        i += 1


def uart_put_hex32(v):
    uart_putc(48)  # '0'
    uart_putc(120) # 'x'
    for i in range(8):
        nib = shr_u(v, 28 - (i << 2)) & 0xF
        if nib < 10:
            uart_putc(48 + nib)
        else:
            uart_putc(55 + nib)


def uart_put_u32(v):
    if v == 0:
        uart_putc(48)
        return
    # In số nguyên không dấu thập phân (dùng đệm tạm trong DDR3 sau DDR_STATE)
    tmp = 0x0002FF40
    n = 0
    x = v
    while x > 0:
        q = udiv(x, 10)
        r = x - q * 10
        mem8[tmp + n] = 48 + r
        n += 1
        x = q
    while n > 0:
        n -= 1
        uart_putc(mem8[tmp + n])


def uart_log_status():
    hw = mem32[CNN_REG_VERSION]
    vst = mem32[VID_STATUS]
    wr = mem32[DDR_STATE_WREADY]
    uart_puts("[LPR-AE350] HW=")
    uart_put_hex32(hw)
    uart_puts(" VID=")
    uart_put_hex32(vst)
    uart_puts(" i2c_done=")
    uart_put_u32(vst & 1)
    uart_puts(" i2c_err=")
    uart_put_u32(shr_u(vst, 1) & 1)
    uart_puts(" tmds=")
    uart_put_u32(shr_u(vst, 2) & 1)
    uart_puts(" cam=")
    uart_put_u32(shr_u(vst, 3) & 1)
    uart_puts(" hd=")
    uart_put_u32(shr_u(vst, 4) & 1)
    uart_puts(" drop=")
    uart_put_u32(shr_u(vst, 5) & 1)
    uart_puts(" uf=")
    uart_put_u32(shr_u(vst, 6) & 1)
    uart_puts(" fb=")
    if mem32[DDR_STATE_TPG] != 0:
        uart_puts("tpg")
    elif mem32[DDR_STATE_FBSRAM] != 0:
        uart_puts("bsram")
    else:
        uart_puts("hd")
    sharp = mem32[VID_SHARP]
    if shr_u(sharp, 16) == 0x5348:
        uart_puts(" sharp=")
        uart_put_u32(sharp & 3)
    uart_puts(" fcnt=")
    uart_put_u32(shr_u(vst, 8) & 0xFF)
    uart_puts(" weights=")
    uart_put_u32(wr)
    uart_puts("\r\n")


def uart_log_lpr_resp(fcnt):
    n_det = mem32[DDR_RESP_BUF]
    det_ms = udiv(mem32[DDR_RESP_BUF + 8], 50000)
    ocr_ms = udiv(mem32[DDR_RESP_BUF + 12], 50000)
    uart_puts("[CAM #")
    uart_put_u32(fcnt)
    uart_puts("] det=")
    uart_put_u32(n_det)
    for i in range(n_det):
        rec = DDR_RESP_BUF + 20 + i * 28
        x0 = mem16[rec]
        y0 = mem16[rec + 2]
        x1 = mem16[rec + 4]
        y1 = mem16[rec + 6]
        sc = mem16[rec + 8]
        tlen = mem16[rec + 10]
        uart_puts(" | ")
        for k in range(tlen):
            uart_putc(mem8[rec + 12 + k])
        uart_puts(" (")
        uart_put_u32(x0)
        uart_putc(44)
        uart_put_u32(y0)
        uart_puts(")-(")
        uart_put_u32(x1)
        uart_putc(44)
        uart_put_u32(y1)
        uart_puts(") sc=")
        uart_put_u32(sc)
    uart_puts(" | det=")
    uart_put_u32(det_ms)
    uart_puts("ms ocr=")
    uart_put_u32(ocr_ms)
    uart_puts("ms\r\n")


def uart_getc():
    while (mem32[UART_LSR] & 0x01) == 0:
        pass
    return mem32[UART_RBR_THR] & 0xFF


def uart_write_u16(v):
    uart_putc(v & 0xFF)
    uart_putc(shr_u(v, 8) & 0xFF)


def uart_write_u32(v):
    uart_putc(v & 0xFF)
    uart_putc(shr_u(v, 8) & 0xFF)
    uart_putc(shr_u(v, 16) & 0xFF)
    uart_putc(shr_u(v, 24) & 0xFF)


def uart_read_u32():
    b0 = uart_getc()
    b1 = uart_getc()
    b2 = uart_getc()
    b3 = uart_getc()
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


def crc16_update(crc, byte_val):
    idx = (shr_u(crc, 8) ^ (byte_val & 0xFF)) & 0xFF
    return ((crc << 8) ^ mem32[CRC16_LUT + (idx << 2)]) & 0xFFFF


def crc16_mem(addr, length):
    crc = 0xFFFF
    for i in range(length):
        crc = crc16_update(crc, mem8[addr + i])
    return crc


def proto_send(cmd, buf_addr, length):
    crc = 0xFFFF
    crc = crc16_update(crc, cmd)
    crc = crc16_update(crc, length & 0xFF)
    crc = crc16_update(crc, shr_u(length, 8) & 0xFF)
    crc = crc16_update(crc, shr_u(length, 16) & 0xFF)
    crc = crc16_update(crc, shr_u(length, 24) & 0xFF)
    uart_putc(0xAA)
    uart_putc(0x55)
    uart_putc(cmd)
    uart_write_u32(length)
    for i in range(length):
        b = mem8[buf_addr + i]
        uart_putc(b)
        crc = crc16_update(crc, b)
    uart_write_u16(crc)


# =============================================================================
# 2. Kiểm tra DDR3 256 KB (Mốc 1)
# =============================================================================
def ddr3_selftest(n_words):
    for i in range(n_words):
        pat = (i * 0x9E3779B1) ^ 0xA5A55A5A
        mem32[DDR_TEST_BASE + (i << 2)] = pat
    errs = 0
    for i in range(n_words):
        pat = (i * 0x9E3779B1) ^ 0xA5A55A5A
        if mem32[DDR_TEST_BASE + (i << 2)] != pat:
            errs += 1
    return errs


# =============================================================================
# 3. Tiền xử lý ảnh số nguyên thuần (Mốc 2)
# =============================================================================
def acquire_hd_frame():
    # Complete any earlier release before asserting a new request.
    mem32[VID_SNAPSHOT] = 0
    for i in range(1024):
        if (mem32[VID_SNAPSHOT] & 1) == 0:
            break
    if (mem32[VID_SNAPSHOT] & 1) != 0:
        return 0
    mem32[VID_SNAPSHOT] = 1
    for i in range(1024):
        if (mem32[VID_SNAPSHOT] & 1) != 0:
            return 1
    mem32[VID_SNAPSHOT] = 0
    return 0


def hd_gray565(pixel):
    r = (pixel >> 11) & 31
    g = (pixel >> 5) & 63
    b = pixel & 31
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return (r + (g << 1) + b) >> 2


def hd_detector_input(dst_addr, center):
    start = VID_HD_FRAME
    step = 16
    if center:
        start = VID_HD_FRAME + 180 * 2560 + 640
        step = 8
    for dy in range(128):
        sy = ((dy * 240) >> 7) * 3
        if center:
            sy = sy >> 1
        row = start + sy * 2560
        out = dst_addr + dy * 160
        for dx in range(160):
            addr = row + dx * step
            a = hd_gray565(mem16[addr])
            b = hd_gray565(mem16[addr + (step >> 1)])
            mem8[out + dx] = ((a + b) >> 1) ^ 0x80


def hd_crop_160x48(x0, y0, x1, y1, dst_addr):
    # The detector returns clamped boxes in the 320x240 coordinate system.
    width = (x1 - x0) * 4
    height = (y1 - y0) * 3
    for dy in range(48):
        sy = y0 * 3 + (dy * height) // 48
        row = VID_HD_FRAME + sy * 2560 + x0 * 8
        out = dst_addr + dy * 160
        for dx in range(160):
            sx = (dx * width) // 160
            mem8[out + dx] = hd_gray565(mem16[row + sx * 2]) ^ 0x80


def resize_320x240_to_160x128_int8(src_addr, dst_addr):
    """Thu nhỏ 320x240 uint8 -> 160x128 signed int8 (p ^ 0x80) bằng nội suy nguyên nhanh."""
    for dy in range(128):
        sy = (dy * 240) // 128
        row_src = src_addr + sy * 320
        row_dst = dst_addr + dy * 160
        for dx in range(160):
            sx = dx << 1
            # Trung bình 2 pixel ngang (box-1x2 chống aliasing) rồi dịch sang int8 (-128..127)
            p0 = mem8[row_src + sx]
            p1 = mem8[row_src + sx + 1]
            avg = (p0 + p1) >> 1
            mem8[row_dst + dx] = (avg ^ 0x80) & 0xFF


def crop_resize_160x48_int8(src_addr, x0, y0, x1, y1, dst_addr):
    """Cắt ROI trên ảnh 320x240 uint8 (đã nới biên) -> resize về 160x48 signed int8 (p ^ 0x80)."""
    cw = x1 - x0
    ch = y1 - y0
    if cw < 4:
        cw = 4
    if ch < 4:
        ch = 4
    for dy in range(48):
        sy = y0 + (dy * ch) // 48
        if sy < 0:
            sy = 0
        if sy > 239:
            sy = 239
        row_src = src_addr + sy * 320
        row_dst = dst_addr + dy * 160
        for dx in range(160):
            sx = x0 + (dx * cw) // 160
            if sx < 0:
                sx = 0
            if sx > 319:
                sx = 319
            p = mem8[row_src + sx]
            mem8[row_dst + dx] = (p ^ 0x80) & 0xFF


# =============================================================================
# 4. Điều khiển FPGA CNN 16x9 PE Accelerator @ 0x40000000
# =============================================================================
def cnn_fpga_run(desc_base, n_layer):
    mem32[CNN_REG_STATUS] = 2              # W1C done
    mem32[CNN_REG_DESCBASE] = desc_base
    mem32[CNN_REG_NLAYER] = n_layer
    mem32[CNN_REG_CTRL] = 1                # Start autonomous multi-layer sequencer
    while (mem32[CNN_REG_STATUS] & 2) == 0:
        pass
    return mem32[CNN_REG_CYCLES]


# =============================================================================
# 5. Hậu xử lý PlateNet-T+ (LUT sigmoid/exp + NMS) & PlateOCR_CTC (Greedy CTC)
# =============================================================================
def box_iou_pct(ax0, ay0, ax1, ay1, bx0, by0, bx1, by1):
    """Tính IoU nhân 100 (0..100) thuần số nguyên."""
    ix0 = ax0 if ax0 > bx0 else bx0
    iy0 = ay0 if ay0 > by0 else by0
    ix1 = ax1 if ax1 < bx1 else bx1
    iy1 = ay1 if ay1 < by1 else by1
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    if union <= 0:
        return 0
    return (inter * 100) // union


def decode_plate_nms(logit_base, out_boxes_addr):
    """Giải mã lưới 5x8x10 int8 tại logit_base -> ghi tối đa MAX_DETS box đã NMS vào DDR3.
    Mỗi box gồm 6 word (24 B): [x0_320, y0_240, x1_320, y1_240, score_u8, kept_flag].
    """
    n_cand = 0
    for gy in range(8):
        for gx in range(10):
            cell = gy * 10 + gx
            q0 = mem8s[logit_base + cell]
            if q0 >= DET_LOGIT_THR:
                q1 = mem8s[logit_base + 80 + cell]
                q2 = mem8s[logit_base + 160 + cell]
                q3 = mem8s[logit_base + 240 + cell]
                q4 = mem8s[logit_base + 320 + cell]

                score = SIG_LUT[q0 + 128]
                sx = SIG_LUT[q1 + 128]
                sy = SIG_LUT[q2 + 128]
                bw = mem32[EXW_LUT + ((q3 + 128) << 2)]
                bh = EXH_LUT[q4 + 128]

                # Toạ độ trong khung 160x128 -> quy đổi sang khung gốc 320x240 (x*2, y*240/128)
                cx160 = (gx << 4) + ((sx * 16) >> 8)
                cy128 = (gy << 4) + ((sy * 16) >> 8)
                x0 = (cx160 - (bw >> 1)) << 1
                x1 = (cx160 + (bw >> 1)) << 1
                y0 = ((cy128 - (bh >> 1)) * 240) >> 7
                y1 = ((cy128 + (bh >> 1)) * 240) >> 7

                # Nới biên an toàn 5% để không cắt lẹm ký tự
                px = (x1 - x0) // 20
                py = (y1 - y0) // 20
                x0 -= px
                x1 += px
                y0 -= py
                y1 += py
                if x0 < 0:
                    x0 = 0
                if y0 < 0:
                    y0 = 0
                if x1 > 319:
                    x1 = 319
                if y1 > 239:
                    y1 = 239

                if n_cand < 80:
                    base = out_boxes_addr + n_cand * 24
                    mem32[base] = x0
                    mem32[base + 4] = y0
                    mem32[base + 8] = x1
                    mem32[base + 12] = y1
                    mem32[base + 16] = score
                    mem32[base + 20] = 1
                    n_cand += 1

    # Sắp xếp giảm dần theo score (insertion/selection sort tại chỗ)
    for i in range(n_cand):
        best = i
        best_s = mem32[out_boxes_addr + i * 24 + 16]
        for j in range(i + 1, n_cand):
            sc = mem32[out_boxes_addr + j * 24 + 16]
            if sc > best_s:
                best_s = sc
                best = j
        if best != i:
            bi = out_boxes_addr + i * 24
            bj = out_boxes_addr + best * 24
            for k in range(6):
                tmp = mem32[bi + (k << 2)]
                mem32[bi + (k << 2)] = mem32[bj + (k << 2)]
                mem32[bj + (k << 2)] = tmp

    # Lọc NMS @ IoU >= 45% và nén danh sách giữ lại
    n_keep = 0
    for i in range(n_cand):
        bi = out_boxes_addr + i * 24
        if mem32[bi + 20] == 0:
            continue
        ax0 = mem32[bi]
        ay0 = mem32[bi + 4]
        ax1 = mem32[bi + 8]
        ay1 = mem32[bi + 12]
        for j in range(i + 1, n_cand):
            bj = out_boxes_addr + j * 24
            if mem32[bj + 20] != 0:
                iou = box_iou_pct(ax0, ay0, ax1, ay1, mem32[bj], mem32[bj + 4], mem32[bj + 8], mem32[bj + 12])
                if iou >= 45:
                    mem32[bj + 20] = 0
        if n_keep < MAX_DETS:
            if n_keep != i:
                bk = out_boxes_addr + n_keep * 24
                for k in range(6):
                    mem32[bk + (k << 2)] = mem32[bi + (k << 2)]
            n_keep += 1
    return n_keep


def ctc_greedy_decode(logit_base, out_str_addr):
    """Giải mã CTC 64x2x30 int8 kết hợp hậu kiểm luật biển số Việt Nam trên logit đỉnh."""
    pk_base = DDR_STAB_RING + 256
    rc_base = DDR_STAB_RING + 320
    prev = -1
    cur_pv = -129
    out_len = 0
    for half in range(2):
        ch_off = 0 if half == 0 else 32
        row_off = 0 if half == 0 else 30
        for t in range(30):
            col_off = ch_off * 60 + row_off + t
            best_c = 0
            best_v = -129
            for c in range(32):
                v = mem8s[logit_base + col_off + c * 60]
                if v > best_v:
                    best_v = v
                    best_c = c
            if best_c != CTC_BLANK and best_c < 31:
                if best_c == prev and out_len > 0:
                    if best_v > cur_pv:
                        cur_pv = best_v
                        mem32[pk_base + ((out_len - 1) << 2)] = col_off
                elif out_len < 15:
                    cur_pv = best_v
                    mem32[pk_base + (out_len << 2)] = col_off
                    mem8[rc_base + out_len] = best_c
                    mem8[out_str_addr + out_len] = ALPHABET[best_c]
                    out_len += 1
            prev = best_c

    if out_len >= 7 and out_len <= 9:
        raw_sum = 0
        vn_sum = 0
        vn_base = DDR_STAB_RING + 352
        for i in range(out_len):
            col_off = mem32[pk_base + (i << 2)]
            rc = mem8[rc_base + i]
            raw_sum += mem8s[logit_base + col_off + rc * 60]
            lo = 0
            hi = 31
            if i == 0:
                lo = 1
                hi = 10
            elif i == 1 or i >= out_len - 4:
                lo = 0
                hi = 10
            elif i == 2:
                lo = 10
                hi = 31
            bc = lo
            bv = -129
            for c in range(lo, hi):
                v = mem8s[logit_base + col_off + c * 60]
                if v > bv:
                    bv = v
                    bc = c
            mem8[vn_base + i] = bc
            vn_sum += bv
        if vn_sum + 24 >= raw_sum:
            for i in range(out_len):
                mem8[out_str_addr + i] = ALPHABET[mem8[vn_base + i]]
    mem8[out_str_addr + out_len] = 0
    return out_len


def stabilize_top_plate():
    if mem32[DDR_STATE_VOTE] == 0:
        return
    n_det = mem32[DDR_RESP_BUF]
    lock_buf = DDR_STAB_RING + 900
    ring_base = DDR_STAB_RING + 512
    if n_det == 0:
        mem32[DDR_STATE_SCNT] = 0
        mem32[DDR_STATE_SPOS] = 0
        mem8[lock_buf] = 0
        return
    rec = DDR_RESP_BUF + 20
    tlen = mem16[rec + 10]
    c0 = mem8[rec + 12]
    c1 = mem8[rec + 13]
    c2 = mem8[rec + 14]
    valid_vn = 0
    if tlen >= 7 and tlen <= 9:
        if c0 >= 49 and c0 <= 57 and c1 >= 48 and c1 <= 57 and c2 >= 65 and c2 <= 90:
            valid_vn = 1

    cnt = mem32[DDR_STATE_SCNT]
    pos = mem32[DDR_STATE_SPOS]
    if cnt == 0:
        mem8[lock_buf] = 0

    if valid_vn != 0:
        slot = ring_base + pos * 20
        mem8[slot] = tlen
        for k in range(tlen):
            mem8[slot + 1 + k] = mem8[rec + 12 + k]
        pos += 1
        if pos >= 15:
            pos = 0
        if cnt < 15:
            cnt += 1
        mem32[DDR_STATE_SPOS] = pos
        mem32[DDR_STATE_SCNT] = cnt

    if cnt == 0:
        return

    # Chọn độ dài chiếm đa số trong 15 khung gần nhất (kèm trễ khóa Hysteresis)
    lock_l = mem8[lock_buf]
    best_l = lock_l if (lock_l >= 7 and lock_l <= 9) else tlen
    best_ln = 0
    for l in range(7, 10):
        ln = 0
        for i in range(cnt):
            if mem8[ring_base + i * 20] == l:
                ln += 1
        eff = ln * 2 + 2 if l == lock_l else ln
        if eff > best_ln:
            best_ln = eff
            best_l = l

    # Bỏ phiếu đa số theo từng vị trí ký tự p = 0..best_l-1 kèm khóa Schmitt 2x
    vbuf = DDR_STAB_RING + 400
    for p in range(best_l):
        for c in range(48, 92):
            mem8[vbuf + c] = 0
        bc = mem8[rec + 12 + p] if p < tlen else 48
        bv = 0
        for i in range(cnt):
            sl = ring_base + i * 20
            if mem8[sl] == best_l:
                ch = mem8[sl + 1 + p]
                if ch >= 48 and ch <= 90:
                    nv = mem8[vbuf + ch] + 1
                    mem8[vbuf + ch] = nv
                    if nv > bv:
                        bv = nv
                        bc = ch
        if lock_l == best_l:
            lch = mem8[lock_buf + 1 + p]
            lv = mem8[vbuf + lch] if (lch >= 48 and lch <= 90) else 0
            if bc != lch and bv <= lv * 2 + 2:
                bc = lch
        mem8[lock_buf + 1 + p] = bc
        mem8[rec + 12 + p] = bc
    mem8[lock_buf] = best_l
    mem8[rec + 12 + best_l] = 0
    mem16[rec + 10] = best_l


# =============================================================================
# 6. Vòng lặp chính xử lý lệnh UART2
# =============================================================================
def handle_command(cmd, length):
    if cmd == CMD_PING:
        mem32[DDR_RESP_BUF] = mem32[CNN_REG_VERSION]
        mem32[DDR_RESP_BUF + 4] = mem32[CNN_REG_STATUS]
        mem32[DDR_RESP_BUF + 8] = rdcycle()
        proto_send(CMD_PING, DDR_RESP_BUF, 12)
        return

    if cmd == CMD_DDR_TEST:
        t0 = rdcycle()
        errs = ddr3_selftest(65536)        # 65536 words = 256 KB
        dt = rdcycle() - t0
        mem32[DDR_RESP_BUF] = errs
        mem32[DDR_RESP_BUF + 4] = dt
        proto_send(CMD_DDR_TEST, DDR_RESP_BUF, 8)
        return

    if cmd == CMD_LOAD_DESC:
        # Payload đặt trong DDR_IMG_320x240: [dst_word_off:u32, words...]
        off = mem32[DDR_IMG_320x240]
        nw = (length - 4) >> 2
        for i in range(nw):
            mem32[CNN_DESC_RAM + ((off + i) << 2)] = mem32[DDR_IMG_320x240 + 4 + (i << 2)]
        mem32[DDR_RESP_BUF] = nw
        proto_send(CMD_LOAD_DESC, DDR_RESP_BUF, 4)
        return

    if cmd == CMD_LOAD_WEIGHTS:
        # Payload đặt trong DDR_IMG_320x240: [dst_word_off:u32, words...]
        off = mem32[DDR_IMG_320x240]
        nw = (length - 4) >> 2
        for i in range(nw):
            mem32[CNN_WEIGHT_RAM + ((off + i) << 2)] = mem32[DDR_IMG_320x240 + 4 + (i << 2)]
        mem32[DDR_STATE_WREADY] = 1
        mem32[DDR_RESP_BUF] = nw
        proto_send(CMD_LOAD_WEIGHTS, DDR_RESP_BUF, 4)
        return

    if cmd == CMD_CRC_MEM:
        c = crc16_mem(DDR_IMG_320x240, length)
        mem32[DDR_RESP_BUF] = c
        proto_send(CMD_CRC_MEM, DDR_RESP_BUF, 4)
        return

    if cmd == CMD_RUN_CNN_RAW:
        # Payload: [desc_base:u32, n_layer:u32, out_bank:u32, out_bytes:u32, in_bytes...]
        d_base = mem32[DDR_IMG_320x240]
        n_lay = mem32[DDR_IMG_320x240 + 4]
        out_bk = mem32[DDR_IMG_320x240 + 8]
        out_nb = mem32[DDR_IMG_320x240 + 12]
        in_nb = length - 16
        for i in range(in_nb):
            mem8[CNN_PING_RAM + i] = mem8[DDR_IMG_320x240 + 16 + i]
        cyc = cnn_fpga_run(d_base, n_lay)
        mem32[DDR_RESP_BUF] = cyc
        src_out = CNN_PONG_RAM if out_bk != 0 else CNN_PING_RAM
        for i in range(out_nb):
            mem8[DDR_RESP_BUF + 4 + i] = mem8[src_out + i]
        proto_send(CMD_RUN_CNN_RAW, DDR_RESP_BUF, 4 + out_nb)
        return

    if cmd == CMD_RUN_LPR:
        mem32[DDR_STATE_HDSEQ] = 256
        mem32[DDR_STATE_SCNT] = 0
        mem32[DDR_STATE_SPOS] = 0
        # Phản chiếu ảnh HIL lên HDMI (nếu có màn hình) + chạy suy luận + cập nhật OSD
        if shr_u(mem32[VID_STATUS], 16) == 0xCA56:
            mem32[VID_CTRL] = 0x06          # hil_fb_mode=1, osd_en=1
            for i in range(76800):
                mem8[VID_FB_BASE + i] = mem8[DDR_IMG_320x240 + i]
        pos = run_lpr_on_ddr_img(0)
        osd_push_from_resp(mem32[DDR_RESP_BUF], mem32[DDR_RESP_BUF + 8], mem32[DDR_RESP_BUF + 12])
        proto_send(CMD_RUN_LPR, DDR_RESP_BUF, pos)
        return


def osd_push_from_resp(n_det, det_cyc, ocr_cyc):
    if shr_u(mem32[VID_STATUS], 16) != 0xCA56:
        return
    n_show = n_det if n_det <= 4 else 4
    mem32[VID_OSD_STATS] = (det_cyc + ocr_cyc) // 50000   # ước lượng ms @ 50 MHz
    for i in range(n_show):
        rec = DDR_RESP_BUF + 20 + i * 28
        slot = VID_OSD_SLOT0 + i * 28
        x0 = mem16[rec]
        y0 = mem16[rec + 2]
        x1 = mem16[rec + 4]
        y1 = mem16[rec + 6]
        sc = mem16[rec + 8]
        tlen = mem16[rec + 10]
        if tlen > 12:
            tlen = 12
        mem32[slot] = (y0 << 16) | (x0 & 0xFFFF)
        mem32[slot + 4] = (y1 << 16) | (x1 & 0xFFFF)
        mem32[slot + 8] = ((tlen & 0xFF) << 8) | (sc & 0xFF)
        t0 = mem8[rec + 12] | (mem8[rec + 13] << 8) | (mem8[rec + 14] << 16) | (mem8[rec + 15] << 24)
        t1 = mem8[rec + 16] | (mem8[rec + 17] << 8) | (mem8[rec + 18] << 16) | (mem8[rec + 19] << 24)
        t2 = mem8[rec + 20] | (mem8[rec + 21] << 8) | (mem8[rec + 22] << 16) | (mem8[rec + 23] << 24)
        mem32[slot + 12] = t0
        mem32[slot + 16] = t1
        mem32[slot + 20] = t2
    mem32[VID_OSD_NBOX] = n_show  # công bố trọn bộ sau khi ghi xong các slot


def run_lpr_on_ddr_img(native_hd):
    led_set(0x03)                          # LED0+LED1 sáng khi đang suy luận
    center = 0
    if native_hd:
        hd_runs = mem32[DDR_STATE_HD_RUNS]
        center = (hd_runs & 3) != 3
        mem32[DDR_STATE_HD_RUNS] = hd_runs + 1
    pre_cyc = 0
    det_cyc = 0
    decode_cyc = 0
    n_det = 0
    for pass_index in range(2):
        t0 = rdcycle()
        if native_hd:
            hd_detector_input(CNN_PING_RAM, center)
        else:
            resize_320x240_to_160x128_int8(DDR_IMG_320x240, CNN_PING_RAM)
        pre_cyc += rdcycle() - t0
        det_cyc += cnn_fpga_run(DET_DESC_BASE, DET_N_LAYERS)
        t2 = rdcycle()
        n_det = decode_plate_nms(CNN_PING_RAM, DDR_WORK_BOXES)
        if center:
            for i in range(n_det):
                bb = DDR_WORK_BOXES + i * 24
                mem32[bb] = 80 + (mem32[bb] >> 1)
                mem32[bb + 4] = 60 + (mem32[bb + 4] >> 1)
                mem32[bb + 8] = 80 + ((mem32[bb + 8] + 1) >> 1)
                mem32[bb + 12] = 60 + ((mem32[bb + 12] + 1) >> 1)
        decode_cyc += rdcycle() - t2
        if n_det != 0 or native_hd == 0:
            break
        center = 1 - center
    t3 = rdcycle()

    # Đóng gói phản hồi:
    #   [n_det:u32, t_pre_cyc:u32, det_cyc:u32, ocr_cyc_sum:u32, t_post_cyc:u32] (20 B)
    #   tiếp theo n_det bản ghi (mỗi bản ghi 28 B):
    #     [x0:u16, y0:u16, x1:u16, y1:u16, score:u16, text_len:u16, text[16]]
    ocr_cyc_sum = 0
    pos = 20
    for i in range(n_det):
        bb = DDR_WORK_BOXES + i * 24
        x0 = mem32[bb]
        y0 = mem32[bb + 4]
        x1 = mem32[bb + 8]
        y1 = mem32[bb + 12]
        sc = mem32[bb + 16]
        if native_hd:
            hd_crop_160x48(x0, y0, x1, y1, CNN_PING_RAM)
        else:
            crop_resize_160x48_int8(DDR_IMG_320x240, x0, y0, x1, y1, CNN_PING_RAM)
        ocr_cyc_sum += cnn_fpga_run(OCR_DESC_BASE, OCR_N_LAYERS)
        tlen = ctc_greedy_decode(CNN_PONG_RAM, DDR_RESP_BUF + pos + 12)
        mem16[DDR_RESP_BUF + pos] = x0
        mem16[DDR_RESP_BUF + pos + 2] = y0
        mem16[DDR_RESP_BUF + pos + 4] = x1
        mem16[DDR_RESP_BUF + pos + 6] = y1
        mem16[DDR_RESP_BUF + pos + 8] = sc
        mem16[DDR_RESP_BUF + pos + 10] = tlen
        pos += 28
    t4 = rdcycle()
    mem32[DDR_RESP_BUF] = n_det
    mem32[DDR_RESP_BUF + 4] = pre_cyc
    mem32[DDR_RESP_BUF + 8] = det_cyc
    mem32[DDR_RESP_BUF + 12] = ocr_cyc_sum
    mem32[DDR_RESP_BUF + 16] = decode_cyc + (t4 - t3)
    led_set(0x09)                          # LED0 + LED3 sáng = sẵn sàng
    return pos


def try_autoload_weights_from_flash():
    # Nếu người dùng nạp lpr_weights.bin vào SPI Flash @ 0x700000 (XIP 0x80100000),
    # tự động nạp Descriptors + Weights vào BSRAM để chạy standalone Camera->HDMI!
    if mem32[FLASH_LPRW_BASE] != LPRW_MAGIC:
        return 0
    desc_off = mem32[FLASH_LPRW_BASE + 12]
    data_off = mem32[FLASH_LPRW_BASE + 16]
    total_b = mem32[FLASH_LPRW_BASE + 20]
    if data_off <= desc_off or total_b <= data_off or total_b > 262144:
        return 0
    n_desc_w = (data_off - desc_off) >> 2
    for i in range(n_desc_w):
        mem32[CNN_DESC_RAM + (i << 2)] = mem32[FLASH_LPRW_BASE + desc_off + (i << 2)]
    n_wt_w = (total_b - data_off) >> 2
    for i in range(n_wt_w):
        mem32[CNN_WEIGHT_RAM + (i << 2)] = mem32[FLASH_LPRW_BASE + data_off + (i << 2)]
    return 1


def live_vid_ctrl():
    if mem32[DDR_STATE_TPG] != 0:
        return 0x0C
    if mem32[DDR_STATE_FBSRAM] != 0:
        return 0x24  # BSRAM live, HIL tắt để camera tiếp tục cập nhật
    return 0x04


def process_live_camera_frame(fcnt):
    vctrl = live_vid_ctrl()
    mem32[VID_CTRL] = vctrl
    native_hd = 0
    if mem32[DDR_STATE_FBSRAM] == 0 and shr_u(mem32[VID_SNAPSHOT], 16) == 0x4844:
        if (mem32[VID_STATUS] & 16) == 0:
            return
        native_hd = acquire_hd_frame()
        if native_hd == 0:
            return
        fcnt = shr_u(mem32[VID_SNAPSHOT], 8) & 255
        if fcnt == mem32[DDR_STATE_HDSEQ]:
            mem32[VID_SNAPSHOT] = 0
            return
        mem32[DDR_STATE_HDSEQ] = fcnt
    else:
        mem32[VID_CTRL] = vctrl | 0x01
        for i in range(76800):
            mem8[DDR_IMG_320x240 + i] = mem8[VID_FB_BASE + i]
        mem32[VID_CTRL] = vctrl
    run_lpr_on_ddr_img(native_hd)
    if native_hd:
        mem32[VID_SNAPSHOT] = 0
    stabilize_top_plate()
    osd_push_from_resp(mem32[DDR_RESP_BUF], mem32[DDR_RESP_BUF + 8], mem32[DDR_RESP_BUF + 12])
    uart_log_lpr_resp(fcnt)


def main():
    gpio_init()
    uart_init()
    led_set(0x01)                           # LED0 = UART2 ready
    uart_puts("\r\n=== LPR RISC-V AE350 + FPGA GW5AST-138B (Python RV32IM) ===\r\n")
    mem32[DDR_STATE_FCNT] = 256
    mem32[DDR_STATE_HD_RUNS] = 0
    mem32[DDR_STATE_HDSEQ] = 256
    mem32[DDR_STATE_FBSRAM] = 0
    mem32[DDR_STATE_TPG] = 0
    mem32[DDR_STATE_VOTE] = 1
    mem32[DDR_STATE_SCNT] = 0
    mem32[DDR_STATE_SPOS] = 0
    mem32[DDR_STATE_WREADY] = try_autoload_weights_from_flash()
    if shr_u(mem32[VID_STATUS], 16) == 0xCA56:
        mem32[VID_CTRL] = 0x04              # live camera mode + osd_en=1 + sharpen=1
    led_set(0x08)                           # LED3 sáng = boot OK
    uart_log_status()
    uart_puts("[LPR-AE350] Ready (115200 8N1). s=status, 0..2=sharp, v=stabilizer, b=bsram/hd, t=tpg.\r\n")

    while True:
        # 1. Ưu tiên xử lý gói UART2 nếu PC HIL gửi xuống (non-blocking poll)
        if (mem32[UART_LSR] & 0x01) != 0:
            b0 = mem32[UART_RBR_THR] & 0xFF
            if b0 == 115 or b0 == 83 or b0 == 63:  # 's', 'S', '?' -> in trạng thái lên terminal
                uart_log_status()
                continue
            if b0 == 118 or b0 == 86:              # 'v', 'V' -> bật/tắt bỏ phiếu ổn định
                mem32[DDR_STATE_VOTE] = mem32[DDR_STATE_VOTE] ^ 1
                mem32[DDR_STATE_SCNT] = 0
                mem32[DDR_STATE_SPOS] = 0
                uart_log_status()
                continue
            if b0 == 98 or b0 == 66:               # 'b', 'B' -> chuyển BSRAM 320x240 / DDR3 HD
                mem32[DDR_STATE_FBSRAM] = mem32[DDR_STATE_FBSRAM] ^ 1
                mem32[DDR_STATE_TPG] = 0
                mem32[DDR_STATE_HDSEQ] = 256
                mem32[VID_SNAPSHOT] = 0
                mem32[VID_CTRL] = live_vid_ctrl()
                uart_log_status()
                continue
            if b0 == 116 or b0 == 84:              # 't', 'T' -> bật/tắt Test Pattern HDMI
                mem32[DDR_STATE_TPG] = mem32[DDR_STATE_TPG] ^ 1
                mem32[VID_CTRL] = live_vid_ctrl()
                uart_log_status()
                continue
            if b0 >= 48 and b0 <= 50:
                if shr_u(mem32[VID_SHARP], 16) == 0x5348:
                    mem32[VID_SHARP] = b0 - 48
                    uart_log_status()
                continue
            if b0 != 0xAA:
                continue
            b1 = uart_getc()
            if b1 != 0x55:
                continue

            cmd = uart_getc()
            length = uart_read_u32()
            crc = 0xFFFF
            crc = crc16_update(crc, cmd)
            crc = crc16_update(crc, length & 0xFF)
            crc = crc16_update(crc, shr_u(length, 8) & 0xFF)
            crc = crc16_update(crc, shr_u(length, 16) & 0xFF)
            crc = crc16_update(crc, shr_u(length, 24) & 0xFF)

            for i in range(length):
                bv = uart_getc()
                mem8[DDR_IMG_320x240 + i] = bv
                crc = crc16_update(crc, bv)

            rx_crc = uart_getc() | (uart_getc() << 8)
            if rx_crc == crc:
                handle_command(cmd, length)
            else:
                mem32[DDR_RESP_BUF] = 0xEEEE0001
                proto_send(0xFF, DDR_RESP_BUF, 4)
            continue

        # 2. Chế độ Standalone Camera OV5640 -> FPGA AI -> HDMI 720p60 OSD + Log Terminal
        if mem32[DDR_STATE_WREADY] != 0 and mem32[DDR_STATE_TPG] == 0:
            vst = mem32[VID_STATUS]
            if shr_u(vst, 16) == 0xCA56 and (vst & 0x08) != 0:
                fc = shr_u(vst, 8) & 0xFF
                if fc != mem32[DDR_STATE_FCNT]:
                    mem32[DDR_STATE_FCNT] = fc
                    process_live_camera_frame(fc)
