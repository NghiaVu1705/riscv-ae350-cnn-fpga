// =============================================================================
// Module  : lpr_video_hdmi_top
// Function: Integrated OV5640 PMOD1+PMOD2 Camera + 40-BSRAM 320x240 Dual-Clock
//           Framebuffer + 1280x720@60Hz Dual-HDMI TX with Plate Box/Text OSD.
//
// MMIO Sub-Regions (decoded by lpr_cnn_accel_top @ 0x4000_0000):
//   0x4008_0000 - 0x4009_2BFF : 320x240 Framebuffer
//     - Read  (AE350): returns 8-bit Grayscale Y (BT.601 from RGB332) replicated
//       across all 4 bytes of rdata32 -> mem8[0x40080000+i] works at any offset!
//     - Write (AE350, when hil_fb_mode=1): converts Gray8 -> RGB332 to display
//       UART2 HIL images directly on HDMI!
//   0x400A_0000 - 0x400A_00FF : Video & OSD Control Registers
//     +0x00 VID_CTRL   (R/W): b0=cam_freeze, b1=hil_fb_mode, b2=osd_en(def 1), b3=tpg_en, b5=live RGB332
//     +0x04 VID_STATUS (R)  : b0=i2c_done, b1=i2c_err, b2=tmds_lock, b3=cam_active,
//                             [15:8]=frame_cnt, [31:16]=0xCA56
//     +0x08 OSD_N_BOX  (R/W): [2:0] number of plates (0..4)
//     +0x0C OSD_STATS  (R/W): user telemetry word (ms / fps)
//     +0x10..+0x7F OSD Slots 0..3 (stride 0x1C = 28 B; slot k @ 0x10 + k*0x1C):
//       +0x00: {y0[15:0], x0[15:0]}
//       +0x04: {y1[15:0], x1[15:0]}
//       +0x08: {text_len[7:0], score[7:0]}
//       +0x0C: chars [3:0]   (little-endian ASCII)
//       +0x10: chars [7:4]
//       +0x14: chars [11:8]
// =============================================================================
`timescale 1ns/1ps

module lpr_video_hdmi_top (
    input  wire        clk_50m,
    input  wire        rst_n,

    // AHB Sub-Slave Interface (HCLK domain, from lpr_cnn_accel_top)
    input  wire        hclk,
    input  wire        hresetn,
    input  wire        ahb_fb_req,     // active cycle on 0x4008_xxxx / 0x4009_xxxx
    input  wire        ahb_reg_req,    // active cycle on 0x400A_xxxx
    input  wire        ahb_wr_fire,    // write strobe (data phase)
    input  wire [16:0] ahb_fb_addr,    // byte offset 0..76799
    input  wire [7:0]  ahb_reg_addr,   // byte offset 0x00..0xFF
    input  wire [31:0] ahb_wdata32,
    output wire [31:0] ahb_fb_rdata32,
    output reg  [31:0] ahb_reg_rdata32,

    // OV5640 PMOD1 + PMOD2 Camera Interface
    inout  wire        cmos_scl,
    inout  wire        cmos_sda,
    input  wire        cmos_vsync,
    input  wire        cmos_href,
    input  wire        cmos_pclk,
    output wire        cmos_xclk,
    input  wire [7:0]  cmos_db,
    output wire        cmos_rst_n,
    output wire        cmos_pwdn,
    output wire [2:0]  i2c_sel,

    // Dual HDMI TX (Tang Mega 138K Pro Dock HDMI0 + HDMI1)
    output wire        tmds_clk_p_0,
    output wire        tmds_clk_n_0,
    output wire [2:0]  tmds_d_p_0,
    output wire [2:0]  tmds_d_n_0,
    output wire        tmds_clk_p_1,
    output wire        tmds_clk_n_1,
    output wire [2:0]  tmds_d_p_1,
    output wire [2:0]  tmds_d_n_1,

    // 256-bit DDR3 HD Video Framebuffer Sideband (to gw_ahb_ddr3_top)
    input  wire         vfb_ddr_clk,
    input  wire         vfb_ddr_rstn,
    input  wire         vfb_cmd_ready,
    input  wire         vfb_wr_data_rdy,
    output wire         vfb_rd_req,
    output wire         vfb_urgent,
    input  wire         vfb_rd_grant,
    output wire         vfb_rd_done,
    output wire         vfb_rd_cmd_en,
    output wire [28:0]  vfb_rd_addr,
    input  wire         vfb_rd_valid,
    input  wire [255:0] vfb_rd_data,
    output wire         vfb_wr_req,
    input  wire         vfb_wr_grant,
    output wire         vfb_wr_done,
    output wire         vfb_wr_cmd_en,
    output wire         vfb_wr_dat_en,
    output wire [28:0]  vfb_wr_addr,
    output wire [255:0] vfb_wr_data,
    output wire         vfb_snapshot_valid,
    output wire [1:0]   vfb_snapshot_bank,

    // Status outputs
    output wire        cam_active_o,
    output wire        tmds_lock_o
);
    assign i2c_sel = 3'b101; // Required by Tang Mega 138K Pro Dock I2C mux

    // -------------------------------------------------------------------------
    // 1. Single PLL: 370 MHz TMDS serial + 74 MHz 720p60 pixel + 24 MHz XCLK
    // -------------------------------------------------------------------------
    wire serial_clk;
    wire video_clk;
    wire tmds_lock;
    assign tmds_lock_o = tmds_lock;

    tmds_cam_pll u_tmds_cam_pll (
        .clkin   (clk_50m),
        .lock    (tmds_lock),
        .clkout0 (serial_clk),
        .clkout1 (video_clk),
        .clkout2 (cmos_xclk)
    );

    wire hdmi_rst_n = rst_n & tmds_lock;

    // -------------------------------------------------------------------------
    // 2. Video & OSD MMIO Registers (HCLK domain)
    // -------------------------------------------------------------------------
    reg        reg_cam_freeze;
    reg        reg_hil_fb_mode;
    reg        reg_live_fb;  // display RGB332 without pausing camera writes (unlike HIL)
    reg        reg_osd_en;
    reg        reg_tpg_en;
    reg        reg_sharpen_en;
    reg [1:0]  reg_sharp_profile;
    reg [2:0]  reg_n_box;
    reg [31:0] reg_osd_stats;

    reg [8:0]  reg_x0  [0:3];
    reg [7:0]  reg_y0  [0:3];
    reg [8:0]  reg_x1  [0:3];
    reg [7:0]  reg_y1  [0:3];
    reg [7:0]  reg_sc  [0:3];
    reg [3:0]  reg_len [0:3];
    reg [31:0] reg_t0  [0:3];
    reg [31:0] reg_t1  [0:3];
    reg [31:0] reg_t2  [0:3];

    wire       i2c_done, i2c_err, cam_active;
    wire [7:0] frame_cnt;
    wire       hd_ready_ddr;
    wire       hd_cam_drop;
    wire       hd_vid_underflow;
    // Level handshake. The DDR arbiter and bank ID stay in the same domain.
    reg        snapshot_request;
    reg [1:0]  snapshot_req_ddr_sync;
    reg [1:0]  snapshot_ack_hclk_sync;
    wire [7:0] snapshot_seq_ddr;
    reg  [7:0] snapshot_seq_hclk;
    always @(posedge vfb_ddr_clk or negedge vfb_ddr_rstn) begin
        if (!vfb_ddr_rstn)
            snapshot_req_ddr_sync <= 2'b00;
        else
            snapshot_req_ddr_sync <= {snapshot_req_ddr_sync[0], snapshot_request};
    end
    assign cam_active_o = cam_active;

    reg [1:0] tmds_lock_sync;
    reg [1:0] hd_ready_hclk_sync;
    reg [1:0] hd_ready_vid_sync;
    reg [1:0] hd_cam_drop_sync;
    reg [1:0] hd_vid_underflow_sync;
    always @(posedge hclk or negedge hresetn) begin
        if (!hresetn) begin
            tmds_lock_sync     <= 2'b00;
            hd_ready_hclk_sync <= 2'b00;
            hd_cam_drop_sync <= 2'b00;
            hd_vid_underflow_sync <= 2'b00;
            snapshot_ack_hclk_sync <= 2'b00;
            snapshot_seq_hclk <= 8'd0;
        end else begin
            tmds_lock_sync     <= {tmds_lock_sync[0], tmds_lock};
            hd_ready_hclk_sync <= {hd_ready_hclk_sync[0], hd_ready_ddr};
            hd_cam_drop_sync <= {hd_cam_drop_sync[0], hd_cam_drop};
            hd_vid_underflow_sync <= {hd_vid_underflow_sync[0], hd_vid_underflow};
            snapshot_ack_hclk_sync <= {snapshot_ack_hclk_sync[0], vfb_snapshot_valid};
            // Bundled data stays stable through the lease. Software samples
            // it after the two-stage acknowledgment crosses into HCLK.
            snapshot_seq_hclk <= snapshot_seq_ddr;
        end
    end

    always @(posedge video_clk or negedge hdmi_rst_n) begin
        if (!hdmi_rst_n) hd_ready_vid_sync <= 2'b00;
        else             hd_ready_vid_sync <= {hd_ready_vid_sync[0], hd_ready_ddr};
    end

    integer si;
    always @(posedge hclk or negedge hresetn) begin
        if (!hresetn) begin
            reg_cam_freeze  <= 1'b0;
            snapshot_request <= 1'b0;
            reg_live_fb     <= 1'b0;
            reg_hil_fb_mode <= 1'b0;
            reg_osd_en      <= 1'b1;
            reg_tpg_en      <= 1'b0;
            reg_sharpen_en  <= 1'b1;
            reg_sharp_profile <= 2'd2;
            reg_n_box       <= 3'd0;
            reg_osd_stats   <= 32'd0;
            for (si = 0; si < 4; si = si + 1) begin
                reg_x0[si]  <= 9'd0;
                reg_y0[si]  <= 8'd0;
                reg_x1[si]  <= 9'd0;
                reg_y1[si]  <= 8'd0;
                reg_sc[si]  <= 8'd0;
                reg_len[si] <= 4'd0;
                reg_t0[si]  <= 32'h2020_2020;
                reg_t1[si]  <= 32'h2020_2020;
                reg_t2[si]  <= 32'h2020_2020;
            end
        end else if (ahb_reg_req && ahb_wr_fire) begin
            case (ahb_reg_addr[7:2])
                6'h00: begin
                    reg_cam_freeze  <= ahb_wdata32[0];
                    reg_live_fb     <= ahb_wdata32[5];
                    reg_hil_fb_mode <= ahb_wdata32[1];
                    reg_osd_en      <= ahb_wdata32[2];
                    reg_tpg_en      <= ahb_wdata32[3];
                    reg_sharpen_en  <= ~ahb_wdata32[4]; // default 0 in SW keeps sharpen ON (1=disable)
                end
                6'h02: reg_n_box     <= ahb_wdata32[2:0];
                6'h03: reg_osd_stats <= ahb_wdata32;
                6'h20: snapshot_request <= ahb_wdata32[0];
                // Slot 0: 0x10..0x24 (word idx 4..9)
                6'h04: begin reg_x0[0] <= ahb_wdata32[8:0];  reg_y0[0] <= ahb_wdata32[23:16]; end
                6'h05: begin reg_x1[0] <= ahb_wdata32[8:0];  reg_y1[0] <= ahb_wdata32[23:16]; end
                6'h06: begin reg_sc[0] <= ahb_wdata32[7:0];  reg_len[0] <= ahb_wdata32[11:8]; end
                6'h07: reg_t0[0] <= ahb_wdata32;
                6'h08: reg_t1[0] <= ahb_wdata32;
                6'h09: reg_t2[0] <= ahb_wdata32;
                // Slot 1: 0x2C..0x40 (word idx 11..16)
                6'h0B: begin reg_x0[1] <= ahb_wdata32[8:0];  reg_y0[1] <= ahb_wdata32[23:16]; end
                6'h0C: begin reg_x1[1] <= ahb_wdata32[8:0];  reg_y1[1] <= ahb_wdata32[23:16]; end
                6'h0D: begin reg_sc[1] <= ahb_wdata32[7:0];  reg_len[1] <= ahb_wdata32[11:8]; end
                6'h0E: reg_t0[1] <= ahb_wdata32;
                6'h0F: reg_t1[1] <= ahb_wdata32;
                6'h10: reg_t2[1] <= ahb_wdata32;
                // Slot 2: 0x48..0x5C (word idx 18..23)
                6'h12: begin reg_x0[2] <= ahb_wdata32[8:0];  reg_y0[2] <= ahb_wdata32[23:16]; end
                6'h13: begin reg_x1[2] <= ahb_wdata32[8:0];  reg_y1[2] <= ahb_wdata32[23:16]; end
                6'h14: begin reg_sc[2] <= ahb_wdata32[7:0];  reg_len[2] <= ahb_wdata32[11:8]; end
                6'h15: reg_t0[2] <= ahb_wdata32;
                6'h16: reg_t1[2] <= ahb_wdata32;
                6'h17: reg_t2[2] <= ahb_wdata32;
                // Slot 3: 0x64..0x78 (word idx 25..30)
                6'h19: begin reg_x0[3] <= ahb_wdata32[8:0];  reg_y0[3] <= ahb_wdata32[23:16]; end
                6'h1A: begin reg_x1[3] <= ahb_wdata32[8:0];  reg_y1[3] <= ahb_wdata32[23:16]; end
                6'h1B: begin reg_sc[3] <= ahb_wdata32[7:0];  reg_len[3] <= ahb_wdata32[11:8]; end
                6'h1C: reg_t0[3] <= ahb_wdata32;
                6'h1D: reg_t1[3] <= ahb_wdata32;
                6'h1E: reg_t2[3] <= ahb_wdata32;
                6'h21: reg_sharp_profile <= ahb_wdata32[1] ? 2'd2 : ahb_wdata32[1:0];
                default: ;
            endcase
        end
    end

    always @(*) begin
        case (ahb_reg_addr[7:2])
            6'h00: ahb_reg_rdata32 = {26'd0, reg_live_fb, ~reg_sharpen_en, reg_tpg_en, reg_osd_en, reg_hil_fb_mode, reg_cam_freeze};
            6'h01: ahb_reg_rdata32 = {16'hCA56, frame_cnt, 1'b0, hd_vid_underflow_sync[1],
                                    hd_cam_drop_sync[1], hd_ready_hclk_sync[1], cam_active,
                                    tmds_lock_sync[1], i2c_err, i2c_done};
            6'h02: ahb_reg_rdata32 = {29'd0, reg_n_box};
            6'h03: ahb_reg_rdata32 = reg_osd_stats;
            6'h21: ahb_reg_rdata32 = {16'h5348, 14'd0, reg_sharp_profile};
            6'h20: ahb_reg_rdata32 = {16'h4844, snapshot_seq_hclk, 7'd0, snapshot_ack_hclk_sync[1]};
            default: ahb_reg_rdata32 = 32'd0;
        endcase
    end

    // -------------------------------------------------------------------------
    // 3. OV5640 Capture + 40-BSRAM 320x240 AI FB + 1280x720 RGB565 DDR3 VFB
    // -------------------------------------------------------------------------
    wire        cam_fb_we;
    wire [16:0] cam_fb_addr;
    wire [7:0]  cam_fb_data;
    wire        cam_paused = ahb_fb_req | reg_cam_freeze | reg_hil_fb_mode;

    wire        cam_hd_rst_n;
    wire        cam_hd_vsync;
    wire        cam_hd_frame_bad;
    wire        cam_hd_pix_vld;
    wire [15:0] cam_hd_pix_data;

    lpr_cam_capture u_cam_cap (
        .clk_50m       (clk_50m),
        .rst_n         (rst_n),
        .hclk          (hclk),
        .hresetn       (hresetn),
        .fb_busy_i     (cam_paused),
        .fb_we_o       (cam_fb_we),
        .fb_addr_o     (cam_fb_addr),
        .fb_data_o     (cam_fb_data),
        .i2c_done_o    (i2c_done),
        .i2c_err_o     (i2c_err),
        .cam_active_o  (cam_active),
        .frame_cnt_o   (frame_cnt),
        .hd_rst_n_o    (cam_hd_rst_n),
        .hd_vsync_o    (cam_hd_vsync),
        .hd_frame_bad_o(cam_hd_frame_bad),
        .hd_pix_vld_o  (cam_hd_pix_vld),
        .hd_pix_data_o (cam_hd_pix_data),
        .cmos_scl      (cmos_scl),
        .cmos_sda      (cmos_sda),
        .cmos_vsync    (cmos_vsync),
        .cmos_href     (cmos_href),
        .cmos_pclk     (cmos_pclk),
        .cmos_db       (cmos_db),
        .cmos_rst_n    (cmos_rst_n),
        .cmos_pwdn     (cmos_pwdn)
    );

    wire        hdmi_hd_vs;
    // Slot writes are staging registers. Writing NBOX last commits a complete
    // set, including zero boxes. Transfer only committed sets at vertical blank.
    // The video side samples on the falling edge, five lines after VS rises.
    wire [535:0] staged_boxes = {
        {reg_x0[3], reg_x0[2], reg_x0[1], reg_x0[0]},
        {reg_y0[3], reg_y0[2], reg_y0[1], reg_y0[0]},
        {reg_x1[3], reg_x1[2], reg_x1[1], reg_x1[0]},
        {reg_y1[3], reg_y1[2], reg_y1[1], reg_y1[0]},
        {reg_len[3], reg_len[2], reg_len[1], reg_len[0]},
        {reg_t2[3], reg_t1[3], reg_t0[3],
                          reg_t2[2], reg_t1[2], reg_t0[2],
                          reg_t2[1], reg_t1[1], reg_t0[1],
                          reg_t2[0], reg_t1[0], reg_t0[0]}
    };
    wire commit_boxes = ahb_reg_req && ahb_wr_fire && (ahb_reg_addr[7:2] == 6'h02);
    reg [538:0] committed_boxes, frame_boxes;
    reg frame_osd_en, frame_tpg_en, frame_cam_active, frame_fb_mode;
    reg [2:0] sharp_vs_sync;
    reg [1:0] sharp_frame_profile;
    always @(posedge hclk or negedge hresetn) begin
        if (!hresetn) begin
            sharp_vs_sync       <= 3'b000;
            sharp_frame_profile <= 2'd2;
            committed_boxes     <= 539'd0;
            frame_boxes         <= 539'd0;
            frame_osd_en        <= 1'b1;
            frame_tpg_en        <= 1'b0;
            frame_cam_active    <= 1'b0;
            frame_fb_mode       <= 1'b0;
        end else begin
            if (commit_boxes)
                committed_boxes <= {ahb_wdata32[2:0], staged_boxes};
            sharp_vs_sync <= {sharp_vs_sync[1:0], hdmi_hd_vs};
            if (sharp_vs_sync[1] && !sharp_vs_sync[2]) begin
                sharp_frame_profile <= reg_sharpen_en ? reg_sharp_profile : 2'd0;
                frame_boxes         <= committed_boxes;
                frame_osd_en        <= reg_osd_en;
                frame_tpg_en        <= reg_tpg_en;
                frame_cam_active    <= cam_active;
                frame_fb_mode       <= reg_hil_fb_mode || reg_live_fb;
            end
        end
    end
    wire        hdmi_hd_rd_en;
    wire [15:0] hdmi_hd_pix_data;

    lpr_ddr_vfb u_ddr_vfb (
        .cam_clk         (cmos_pclk),
        .cam_rst_n       (cam_hd_rst_n),
        .cam_vsync       (cam_hd_vsync),
        .cam_frame_bad   (cam_hd_frame_bad),
        .cam_pix_vld     (cam_hd_pix_vld),
        .cam_pix_data    (cam_hd_pix_data),
        .vid_clk         (video_clk),
        .vid_rst_n       (hdmi_rst_n),
        .vid_vsync       (hdmi_hd_vs),
        .vid_de          (hdmi_hd_rd_en),
        .vid_pix_data    (hdmi_hd_pix_data),
        .hd_ready_o      (hd_ready_ddr),
        .snapshot_req_i  (snapshot_req_ddr_sync[1]),
        .snapshot_valid_o(vfb_snapshot_valid),
        .snapshot_bank_o (vfb_snapshot_bank),
        .snapshot_seq_o  (snapshot_seq_ddr),
        .cam_drop_o      (hd_cam_drop),
        .vid_underflow_o (hd_vid_underflow),
        .ddr_clk         (vfb_ddr_clk),
        .ddr_rst_n       (vfb_ddr_rstn),
        .vfb_rd_req      (vfb_rd_req),
        .vfb_urgent      (vfb_urgent),
        .vfb_rd_grant    (vfb_rd_grant),
        .vfb_rd_done     (vfb_rd_done),
        .vfb_rd_cmd_en   (vfb_rd_cmd_en),
        .vfb_rd_addr     (vfb_rd_addr),
        .ddr_cmd_ready   (vfb_cmd_ready),
        .ddr_rd_valid    (vfb_rd_valid),
        .ddr_rd_data     (vfb_rd_data),
        .vfb_wr_req      (vfb_wr_req),
        .vfb_wr_grant    (vfb_wr_grant),
        .vfb_wr_done     (vfb_wr_done),
        .vfb_wr_cmd_en   (vfb_wr_cmd_en),
        .vfb_wr_dat_en   (vfb_wr_dat_en),
        .vfb_wr_addr     (vfb_wr_addr),
        .vfb_wr_data     (vfb_wr_data),
        .ddr_wr_data_rdy (vfb_wr_data_rdy)
    );

    // Extract active byte from 32-bit AHB write (for HIL grayscale display on HDMI)
    reg [7:0] ahb_wr_byte;
    always @(*) begin
        case (ahb_fb_addr[1:0])
            2'd0: ahb_wr_byte = ahb_wdata32[7:0];
            2'd1: ahb_wr_byte = ahb_wdata32[15:8];
            2'd2: ahb_wr_byte = ahb_wdata32[23:16];
            2'd3: ahb_wr_byte = ahb_wdata32[31:24];
        endcase
    end
    wire [7:0] ahb_wr_rgb332 = {ahb_wr_byte[7:5], ahb_wr_byte[7:5], ahb_wr_byte[7:6]};

    wire        fb_porta_we   = ahb_fb_req ? (ahb_wr_fire & reg_hil_fb_mode) : cam_fb_we;
    wire [16:0] fb_porta_addr = ahb_fb_req ? ahb_fb_addr                     : cam_fb_addr;
    wire [7:0]  fb_porta_wd   = ahb_fb_req ? ahb_wr_rgb332                   : cam_fb_data;
    wire [7:0]  fb_porta_rd;

    wire [16:0] hdmi_fb_addr;
    wire [7:0]  hdmi_fb_data;

    lpr_video_fb u_video_fb (
        .clk_a  (hclk),
        .we_a   (fb_porta_we),
        .addr_a (fb_porta_addr),
        .wd_a   (fb_porta_wd),
        .rd_a   (fb_porta_rd),
        .clk_b  (video_clk),
        .addr_b (hdmi_fb_addr),
        .rd_b   (hdmi_fb_data)
    );

    // On-the-fly RGB332 -> Gray8 ((R + 2*G + B) >> 2: 0 DSPs, 2 LUTs, bit-exact when R=G=B)
    // Registered 1 cycle so DPB->AE350 HRDATA breaks into 2 short hops (clean >55 MHz!)
    wire [7:0] r8_a = {fb_porta_rd[7:5], fb_porta_rd[7:5], fb_porta_rd[7:6]};
    wire [7:0] g8_a = {fb_porta_rd[4:2], fb_porta_rd[4:2], fb_porta_rd[4:3]};
    wire [7:0] b8_a = {fb_porta_rd[1:0], fb_porta_rd[1:0], fb_porta_rd[1:0], fb_porta_rd[1:0]};
    wire [9:0] y_sum = {2'b00, r8_a} + {1'b0, g8_a, 1'b0} + {2'b00, b8_a};
    reg  [7:0] gray8_q;
    always @(posedge hclk or negedge hresetn) begin
        if (!hresetn) gray8_q <= 8'd0;
        else          gray8_q <= y_sum[9:2];
    end
    assign ahb_fb_rdata32 = {4{gray8_q}};

    // -------------------------------------------------------------------------
    // 4. 1280x720@60Hz HDMI OSD + Dual DVI_TX_Top (HDMI0 + HDMI1)
    // -------------------------------------------------------------------------
    wire       rgb_vs, rgb_hs, rgb_de;
    wire [7:0] rgb_r, rgb_g, rgb_b;

    lpr_hdmi_osd u_hdmi_osd (
        .video_clk      (video_clk),
        .rst_n          (hdmi_rst_n),
        .fb_rd_addr_o   (hdmi_fb_addr),
        .fb_rd_data_i   (hdmi_fb_data),
        .hd_vs_o        (hdmi_hd_vs),
        .hd_rd_en_o     (hdmi_hd_rd_en),
        .hd_pix_data_i  (hdmi_hd_pix_data),
        .hd_ready_i     (hd_ready_vid_sync[1]),
        .sharp_profile_i(sharp_frame_profile),
        .osd_en_i       (frame_osd_en),
        .tpg_en_i       (frame_tpg_en),
        .cam_active_i   (frame_cam_active),
        .hil_fb_mode_i  (frame_fb_mode),
        .osd_n_box_i    (frame_boxes[538:536]),
        .box_x0_flat_i  (frame_boxes[535:500]),
        .box_y0_flat_i  (frame_boxes[499:468]),
        .box_x1_flat_i  (frame_boxes[467:432]),
        .box_y1_flat_i  (frame_boxes[431:400]),
        .box_len_flat_i (frame_boxes[399:384]),
        .box_txt_flat_i (frame_boxes[383:0]),
        .rgb_vs_o       (rgb_vs),
        .rgb_hs_o       (rgb_hs),
        .rgb_de_o       (rgb_de),
        .rgb_r_o        (rgb_r),
        .rgb_g_o        (rgb_g),
        .rgb_b_o        (rgb_b)
    );

    DVI_TX_Top u_dvi_tx_0 (
        .I_rst_n       (hdmi_rst_n),
        .I_serial_clk  (serial_clk),
        .I_rgb_clk     (video_clk),
        .I_rgb_vs      (rgb_vs),
        .I_rgb_hs      (rgb_hs),
        .I_rgb_de      (rgb_de),
        .I_rgb_r       (rgb_r),
        .I_rgb_g       (rgb_g),
        .I_rgb_b       (rgb_b),
        .O_tmds_clk_p  (tmds_clk_p_0),
        .O_tmds_clk_n  (tmds_clk_n_0),
        .O_tmds_data_p (tmds_d_p_0),
        .O_tmds_data_n (tmds_d_n_0)
    );

    DVI_TX_Top u_dvi_tx_1 (
        .I_rst_n       (hdmi_rst_n),
        .I_serial_clk  (serial_clk),
        .I_rgb_clk     (video_clk),
        .I_rgb_vs      (rgb_vs),
        .I_rgb_hs      (rgb_hs),
        .I_rgb_de      (rgb_de),
        .I_rgb_r       (rgb_r),
        .I_rgb_g       (rgb_g),
        .I_rgb_b       (rgb_b),
        .O_tmds_clk_p  (tmds_clk_p_1),
        .O_tmds_clk_n  (tmds_clk_n_1),
        .O_tmds_data_p (tmds_d_p_1),
        .O_tmds_data_n (tmds_d_n_1)
    );
endmodule
