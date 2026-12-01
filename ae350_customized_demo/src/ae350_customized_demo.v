
// RiscV_AE350_SOC customized demo
// DDR3 Memory Interface IP customized and configured
module ae350_customized_demo
(
    input CLK,
    input RSTN,
    // GPIO
    inout [3:0] LED,     // 3:0 (LED[3] = board LED4, pin N21)
    inout [2:0] KEY,     // 6:4
    // UART2
    output UART2_TXD,
    input  UART2_RXD,
    // SPI Flash Memory
    inout FLASH_SPI_CSN,
    inout FLASH_SPI_MISO,
    inout FLASH_SPI_MOSI,
    inout FLASH_SPI_CLK,
    inout FLASH_SPI_HOLDN,
    inout FLASH_SPI_WPN,
    // DDR3 Memory
    output DDR3_INIT,
    output [2:0] DDR3_BANK,
    output DDR3_CS_N,
    output DDR3_RAS_N,
    output DDR3_CAS_N,
    output DDR3_WE_N,
    output DDR3_CK,
    output DDR3_CK_N,
    output DDR3_CKE,
    output DDR3_RESET_N,
    output DDR3_ODT,
    output [15:0] DDR3_ADDR,
    output [3:0] DDR3_DM,
    inout [31:0] DDR3_DQ,
    inout [3:0] DDR3_DQS,
    inout [3:0] DDR3_DQS_N,
    // JTAG
    input TCK_IN,
    input TMS_IN,
    input TRST_IN,
    input TDI_IN,
    output TDO_OUT,
    // OV5640 Camera (PMOD1 + PMOD2 on Tang Mega 138K Pro Dock)
    inout        cmos_scl,
    inout        cmos_sda,
    input        cmos_vsync,
    input        cmos_href,
    input        cmos_pclk,
    output       cmos_xclk,
    input  [7:0] cmos_db,
    output       cmos_rst_n,
    output       cmos_pwdn,
    output [2:0] i2c_sel,
    // Dual HDMI TX (720p60 with live LPR OSD overlay)
    output       tmds_clk_p_0,
    output       tmds_clk_n_0,
    output [2:0] tmds_d_p_0,
    output [2:0] tmds_d_n_0,
    output       tmds_clk_p_1,
    output       tmds_clk_n_1,
    output [2:0] tmds_d_p_1,
    output [2:0] tmds_d_n_1
);


wire CORE_CLK;
wire DDR_CLK;
wire AHB_CLK;
wire APB_CLK;
wire RTC_CLK;

wire DDR3_MEMORY_CLK;
wire DDR3_CLK_IN;
wire DDR3_LOCK;
wire DDR3_STOP;


// Gowin_PLL_AE350 instantiation
Gowin_PLL_AE350 u_Gowin_PLL_AE350
(
    .clkout0(DDR_CLK),          // 50MHz
    .clkout1(CORE_CLK),         // 800MHz
    .clkout2(AHB_CLK),          // 100MHz
    .clkout3(APB_CLK),          // 100MHz
    .clkout4(RTC_CLK),          // 10MHz
    .clkin(CLK),
    .enclk0(1'b1),
    .enclk1(1'b1),
    .enclk2(1'b1),
    .enclk3(1'b1),
    .enclk4(1'b1)
);


// Gowin_PLL_DDR3 instantiation
Gowin_PLL_DDR3 u_Gowin_PLL_DDR3
(
    .lock(DDR3_LOCK),
    .clkout0(DDR3_CLK_IN),          // 50MHz
    .clkout2(DDR3_MEMORY_CLK),      // 200MHz
    .clkin(CLK),
    .reset(1'b0),                   // Enforce
    .enclk0(1'b1),
    .enclk2(DDR3_STOP)
);


wire ae350_rstn;                    // AE350 power on and hardware reset in
wire ddr3_rstn;                     // DDR3 memory reset in
wire ddr3_init_completed;           // DDR3 memory initialized completed

assign DDR3_INIT = ~ddr3_init_completed;


// key_debounce instantiation
// DDR3 memory reset in key debounce
key_debounce u_key_debounce_ddr3
(
    .out(ddr3_rstn),
    .in(RSTN),
    .clk(CLK),      // 50MHz
    .rstn(1'b1)
);


// key_debounce instantiation
// AE350 power on and hardware reset in key debounce
key_debounce u_key_debounce_ae350
(
    .out(ae350_rstn),
    .in(ddr3_init_completed),
    .clk(CLK),      // 50MHz
    .rstn(1'b1)
);


// DDR AHB signals (Master from AE350 -> 2-Slave Interconnect)
wire [63:0] DDR_HRDATA;
wire        DDR_HREADY;
wire        DDR_HRESP;
wire [31:0] DDR_HADDR;
wire [2:0]  DDR_HBURST;
wire [3:0]  DDR_HPROT;
wire [2:0]  DDR_HSIZE;
wire [1:0]  DDR_HTRANS;
wire [63:0] DDR_HWDATA;
wire        DDR_HWRITE;
wire        DDR_HCLK;
wire        DDR_HRSTN;

// Slave 0: DDR3 (0x0000_0000 - 0x3FFF_FFFF)
wire        s0_ddr_hsel;
wire        s0_ddr_hready_in;
wire [63:0] s0_ddr_hrdata;
wire        s0_ddr_hready_out;
wire [1:0]  s0_ddr_hresp;

// Slave 1: LPR CNN Accelerator (0x4000_0000 - 0x4FFF_FFFF)
wire        s1_cnn_hsel;
wire        s1_cnn_hready_in;
wire [63:0] s1_cnn_hrdata;
wire        s1_cnn_hready_out;
wire        s1_cnn_hresp;
wire        cnn_busy;
wire        cnn_done;

ahb64_interconnect_2s u_ahb_ic
(
    .HCLK          (DDR_HCLK),
    .HRESETN       (DDR_HRSTN),
    .M_HADDR       (DDR_HADDR),
    .M_HTRANS      (DDR_HTRANS),
    .M_HWRITE      (DDR_HWRITE),
    .M_HSIZE       (DDR_HSIZE),
    .M_HBURST      (DDR_HBURST),
    .M_HWDATA      (DDR_HWDATA),
    .M_HRDATA      (DDR_HRDATA),
    .M_HREADY      (DDR_HREADY),
    .M_HRESP       (DDR_HRESP),
    .S0_HSEL       (s0_ddr_hsel),
    .S0_HREADY_IN  (s0_ddr_hready_in),
    .S0_HRDATA     (s0_ddr_hrdata),
    .S0_HREADY_OUT (s0_ddr_hready_out),
    .S0_HRESP      (s0_ddr_hresp),
    .S1_HSEL       (s1_cnn_hsel),
    .S1_HREADY_IN  (s1_cnn_hready_in),
    .S1_HRDATA     (s1_cnn_hrdata),
    .S1_HREADY_OUT (s1_cnn_hready_out),
    .S1_HRESP      (s1_cnn_hresp)
);

// LPR 16x9 PE INT8 CNN Accelerator @ 0x4000_0000 + Video/HDMI sideband (0x4008_0000)
wire        vid_fb_req;
wire        vid_reg_req;
wire        vid_wr_fire;
wire [16:0] vid_fb_addr;
wire [7:0]  vid_reg_addr;
wire [31:0] vid_wdata32;
wire [31:0] vid_fb_rdata32;
wire [31:0] vid_reg_rdata32;
wire        cam_active;
wire        tmds_lock;

lpr_cnn_accel_top u_lpr_cnn_accel
(
    .HCLK            (DDR_HCLK),
    .HRESETN         (DDR_HRSTN),
    .HSEL            (s1_cnn_hsel),
    .HREADY_IN       (s1_cnn_hready_in),
    .HADDR           (DDR_HADDR),
    .HTRANS          (DDR_HTRANS),
    .HWRITE          (DDR_HWRITE),
    .HSIZE           (DDR_HSIZE),
    .HWDATA          (DDR_HWDATA),
    .HRDATA          (s1_cnn_hrdata),
    .HREADY_OUT      (s1_cnn_hready_out),
    .HRESP           (s1_cnn_hresp),
    .cnn_busy_o      (cnn_busy),
    .cnn_done_o      (cnn_done),
    .vid_fb_req_o    (vid_fb_req),
    .vid_reg_req_o   (vid_reg_req),
    .vid_wr_fire_o   (vid_wr_fire),
    .vid_fb_addr_o   (vid_fb_addr),
    .vid_reg_addr_o  (vid_reg_addr),
    .vid_wdata32_o   (vid_wdata32),
    .vid_fb_rdata32_i(vid_fb_rdata32),
    .vid_reg_rdata32_i(vid_reg_rdata32)
);

// OV5640 PMOD1+PMOD2 Camera + 40-BSRAM 320x240 FB + Dual-HDMI 720p60 OSD
lpr_video_hdmi_top u_lpr_video_hdmi
(
    .clk_50m         (CLK),
    .rst_n           (ddr3_rstn),
    .hclk            (DDR_HCLK),
    .hresetn         (DDR_HRSTN),
    .ahb_fb_req      (vid_fb_req),
    .ahb_reg_req     (vid_reg_req),
    .ahb_wr_fire     (vid_wr_fire),
    .ahb_fb_addr     (vid_fb_addr),
    .ahb_reg_addr    (vid_reg_addr),
    .ahb_wdata32     (vid_wdata32),
    .ahb_fb_rdata32  (vid_fb_rdata32),
    .ahb_reg_rdata32 (vid_reg_rdata32),
    .cmos_scl        (cmos_scl),
    .cmos_sda        (cmos_sda),
    .cmos_vsync      (cmos_vsync),
    .cmos_href       (cmos_href),
    .cmos_pclk       (cmos_pclk),
    .cmos_xclk       (cmos_xclk),
    .cmos_db         (cmos_db),
    .cmos_rst_n      (cmos_rst_n),
    .cmos_pwdn       (cmos_pwdn),
    .i2c_sel         (i2c_sel),
    .tmds_clk_p_0    (tmds_clk_p_0),
    .tmds_clk_n_0    (tmds_clk_n_0),
    .tmds_d_p_0      (tmds_d_p_0),
    .tmds_d_n_0      (tmds_d_n_0),
    .tmds_clk_p_1    (tmds_clk_p_1),
    .tmds_clk_n_1    (tmds_clk_n_1),
    .tmds_d_p_1      (tmds_d_p_1),
    .tmds_d_n_1      (tmds_d_n_1),
    .cam_active_o    (cam_active),
    .tmds_lock_o     (tmds_lock)
);


// gw_ahb_ddr3_top instantiation
gw_ahb_ddr3_top u_gw_ahb_ddr3_top
(
    // DDR3 I/F
    .DDR3_MEMORY_CLK(DDR3_MEMORY_CLK),  // Memory clock 400MHz
    .DDR3_CLK_IN(DDR3_CLK_IN),          // Clock input 50MHz
    .DDR3_RSTN(ddr3_rstn),              // Reset input
    .DDR3_LOCK(DDR3_LOCK),              // PLL lock
    .DDR3_STOP(DDR3_STOP),              // PLL stop
    .DDR3_INIT(ddr3_init_completed),    // Initialized
    .DDR3_BANK(DDR3_BANK),
    .DDR3_CS_N(DDR3_CS_N),
    .DDR3_RAS_N(DDR3_RAS_N),
    .DDR3_CAS_N(DDR3_CAS_N),
    .DDR3_WE_N(DDR3_WE_N),
    .DDR3_CK(DDR3_CK),
    .DDR3_CK_N(DDR3_CK_N),
    .DDR3_CKE(DDR3_CKE),
    .DDR3_RESET_N(DDR3_RESET_N),
    .DDR3_ODT(DDR3_ODT),
    .DDR3_ADDR(DDR3_ADDR),
    .DDR3_DM(DDR3_DM),
    .DDR3_DQ(DDR3_DQ),
    .DDR3_DQS(DDR3_DQS),
    .DDR3_DQS_N(DDR3_DQS_N),
    // AHB bus I/F
    .HCLK(DDR_HCLK),
    .HRESETN(DDR_HRSTN),
    .HSEL(s0_ddr_hsel),
    .HREADY_IN(s0_ddr_hready_in),
    .HADDR(DDR_HADDR),
    .HSIZE(DDR_HSIZE),
    .HWRITE(DDR_HWRITE),
    .HTRANS(DDR_HTRANS),
    .HBURST(DDR_HBURST),
    .HWDATA(DDR_HWDATA),
    .HREADY_O(s0_ddr_hready_out),
    .HRESP(s0_ddr_hresp),
    .HRDATA(s0_ddr_hrdata)
);


// RiscV_AE350_SOC_Top instantiation
RiscV_AE350_SOC_Top u_RiscV_AE350_SOC_Top
(
    .FLASH_SPI_CSN(FLASH_SPI_CSN),
    .FLASH_SPI_MISO(FLASH_SPI_MISO),
    .FLASH_SPI_MOSI(FLASH_SPI_MOSI),
    .FLASH_SPI_CLK(FLASH_SPI_CLK),
    .FLASH_SPI_HOLDN(FLASH_SPI_HOLDN),
    .FLASH_SPI_WPN(FLASH_SPI_WPN),
    .DDR_HRDATA(DDR_HRDATA),
    .DDR_HREADY(DDR_HREADY),
    .DDR_HRESP(DDR_HRESP),
    .DDR_HADDR(DDR_HADDR),
    .DDR_HBURST(DDR_HBURST),
    .DDR_HPROT(DDR_HPROT),
    .DDR_HSIZE(DDR_HSIZE),
    .DDR_HTRANS(DDR_HTRANS),
    .DDR_HWDATA(DDR_HWDATA),
    .DDR_HWRITE(DDR_HWRITE),
    .DDR_HCLK(DDR_HCLK),
    .DDR_HRSTN(DDR_HRSTN),
    .TCK_IN(TCK_IN),
    .TMS_IN(TMS_IN),
    .TRST_IN(TRST_IN),
    .TDI_IN(TDI_IN),
    .TDO_OUT(TDO_OUT),
    .TDO_OE(),
    .UART2_TXD(UART2_TXD),
    .UART2_RTSN(),
    .UART2_RXD(UART2_RXD),
    .UART2_CTSN(),
    .UART2_DCDN(),
    .UART2_DSRN(),
    .UART2_RIN(),
    .UART2_DTRN(),
    .UART2_OUT1N(),
    .UART2_OUT2N(),
    .GPIO({KEY, LED}),
    .CORE_CLK(CORE_CLK),
    .DDR_CLK(DDR_CLK),
    .AHB_CLK(AHB_CLK),
    .APB_CLK(APB_CLK),
    .RTC_CLK(RTC_CLK),
    .POR_RSTN(ae350_rstn),              // AE350 CPU core power on reset, 0 is reset state
    .HW_RSTN(ae350_rstn)                // AE350 hardware reset, 0 is reset state
);

endmodule