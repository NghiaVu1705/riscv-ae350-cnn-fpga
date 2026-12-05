// =============================================================================
// Module  : lpr_hdmi_osd
// Function: 1280x720@60Hz HDMI Video Timing + 320x240->1280x720 (4x3) Upscaler
//           + 4-Slot License Plate Bounding Box & Text OSD Overlay (0 BSRAMs)
//           + Auto Color-Bar Fallback when OV5640 camera is absent.
// =============================================================================
`timescale 1ns/1ps

module lpr_font8x8_rom (
    input  wire [7:0] ascii,
    input  wire [2:0] row,
    output reg  [7:0] bits
);
    always @(*) begin
        case ({ascii, row})
            // '0' (0x30)
            {8'h30, 3'd0}: bits = 8'b00111100;
            {8'h30, 3'd1}: bits = 8'b01100110;
            {8'h30, 3'd2}: bits = 8'b01101110;
            {8'h30, 3'd3}: bits = 8'b01110110;
            {8'h30, 3'd4}: bits = 8'b01100110;
            {8'h30, 3'd5}: bits = 8'b01100110;
            {8'h30, 3'd6}: bits = 8'b00111100;
            {8'h30, 3'd7}: bits = 8'b00000000;
            // '1' (0x31)
            {8'h31, 3'd0}: bits = 8'b00011000;
            {8'h31, 3'd1}: bits = 8'b00111000;
            {8'h31, 3'd2}: bits = 8'b00011000;
            {8'h31, 3'd3}: bits = 8'b00011000;
            {8'h31, 3'd4}: bits = 8'b00011000;
            {8'h31, 3'd5}: bits = 8'b00011000;
            {8'h31, 3'd6}: bits = 8'b01111110;
            {8'h31, 3'd7}: bits = 8'b00000000;
            // '2' (0x32)
            {8'h32, 3'd0}: bits = 8'b00111100;
            {8'h32, 3'd1}: bits = 8'b01100110;
            {8'h32, 3'd2}: bits = 8'b00000110;
            {8'h32, 3'd3}: bits = 8'b00011100;
            {8'h32, 3'd4}: bits = 8'b00110000;
            {8'h32, 3'd5}: bits = 8'b01100000;
            {8'h32, 3'd6}: bits = 8'b01111110;
            {8'h32, 3'd7}: bits = 8'b00000000;
            // '3' (0x33)
            {8'h33, 3'd0}: bits = 8'b00111100;
            {8'h33, 3'd1}: bits = 8'b01100110;
            {8'h33, 3'd2}: bits = 8'b00000110;
            {8'h33, 3'd3}: bits = 8'b00011100;
            {8'h33, 3'd4}: bits = 8'b00000110;
            {8'h33, 3'd5}: bits = 8'b01100110;
            {8'h33, 3'd6}: bits = 8'b00111100;
            {8'h33, 3'd7}: bits = 8'b00000000;
            // '4' (0x34)
            {8'h34, 3'd0}: bits = 8'b00001100;
            {8'h34, 3'd1}: bits = 8'b00011100;
            {8'h34, 3'd2}: bits = 8'b00111100;
            {8'h34, 3'd3}: bits = 8'b01101100;
            {8'h34, 3'd4}: bits = 8'b01111110;
            {8'h34, 3'd5}: bits = 8'b00001100;
            {8'h34, 3'd6}: bits = 8'b00001100;
            {8'h34, 3'd7}: bits = 8'b00000000;
            // '5' (0x35)
            {8'h35, 3'd0}: bits = 8'b01111110;
            {8'h35, 3'd1}: bits = 8'b01100000;
            {8'h35, 3'd2}: bits = 8'b01111100;
            {8'h35, 3'd3}: bits = 8'b00000110;
            {8'h35, 3'd4}: bits = 8'b00000110;
            {8'h35, 3'd5}: bits = 8'b01100110;
            {8'h35, 3'd6}: bits = 8'b00111100;
            {8'h35, 3'd7}: bits = 8'b00000000;
            // '6' (0x36)
            {8'h36, 3'd0}: bits = 8'b00111100;
            {8'h36, 3'd1}: bits = 8'b01100000;
            {8'h36, 3'd2}: bits = 8'b01111100;
            {8'h36, 3'd3}: bits = 8'b01100110;
            {8'h36, 3'd4}: bits = 8'b01100110;
            {8'h36, 3'd5}: bits = 8'b01100110;
            {8'h36, 3'd6}: bits = 8'b00111100;
            {8'h36, 3'd7}: bits = 8'b00000000;
            // '7' (0x37)
            {8'h37, 3'd0}: bits = 8'b01111110;
            {8'h37, 3'd1}: bits = 8'b00000110;
            {8'h37, 3'd2}: bits = 8'b00001100;
            {8'h37, 3'd3}: bits = 8'b00011000;
            {8'h37, 3'd4}: bits = 8'b00110000;
            {8'h37, 3'd5}: bits = 8'b00110000;
            {8'h37, 3'd6}: bits = 8'b00110000;
            {8'h37, 3'd7}: bits = 8'b00000000;
            // '8' (0x38)
            {8'h38, 3'd0}: bits = 8'b00111100;
            {8'h38, 3'd1}: bits = 8'b01100110;
            {8'h38, 3'd2}: bits = 8'b01100110;
            {8'h38, 3'd3}: bits = 8'b00111100;
            {8'h38, 3'd4}: bits = 8'b01100110;
            {8'h38, 3'd5}: bits = 8'b01100110;
            {8'h38, 3'd6}: bits = 8'b00111100;
            {8'h38, 3'd7}: bits = 8'b00000000;
            // '9' (0x39)
            {8'h39, 3'd0}: bits = 8'b00111100;
            {8'h39, 3'd1}: bits = 8'b01100110;
            {8'h39, 3'd2}: bits = 8'b01100110;
            {8'h39, 3'd3}: bits = 8'b00111110;
            {8'h39, 3'd4}: bits = 8'b00000110;
            {8'h39, 3'd5}: bits = 8'b01100110;
            {8'h39, 3'd6}: bits = 8'b00111100;
            {8'h39, 3'd7}: bits = 8'b00000000;
            // 'A' (0x41)
            {8'h41, 3'd0}: bits = 8'b00011000;
            {8'h41, 3'd1}: bits = 8'b00111100;
            {8'h41, 3'd2}: bits = 8'b01100110;
            {8'h41, 3'd3}: bits = 8'b01100110;
            {8'h41, 3'd4}: bits = 8'b01111110;
            {8'h41, 3'd5}: bits = 8'b01100110;
            {8'h41, 3'd6}: bits = 8'b01100110;
            {8'h41, 3'd7}: bits = 8'b00000000;
            // 'B' (0x42)
            {8'h42, 3'd0}: bits = 8'b01111100;
            {8'h42, 3'd1}: bits = 8'b01100110;
            {8'h42, 3'd2}: bits = 8'b01100110;
            {8'h42, 3'd3}: bits = 8'b01111100;
            {8'h42, 3'd4}: bits = 8'b01100110;
            {8'h42, 3'd5}: bits = 8'b01100110;
            {8'h42, 3'd6}: bits = 8'b01111100;
            {8'h42, 3'd7}: bits = 8'b00000000;
            // 'C' (0x43)
            {8'h43, 3'd0}: bits = 8'b00111100;
            {8'h43, 3'd1}: bits = 8'b01100110;
            {8'h43, 3'd2}: bits = 8'b01100000;
            {8'h43, 3'd3}: bits = 8'b01100000;
            {8'h43, 3'd4}: bits = 8'b01100000;
            {8'h43, 3'd5}: bits = 8'b01100110;
            {8'h43, 3'd6}: bits = 8'b00111100;
            {8'h43, 3'd7}: bits = 8'b00000000;
            // 'D' (0x44)
            {8'h44, 3'd0}: bits = 8'b01111000;
            {8'h44, 3'd1}: bits = 8'b01101100;
            {8'h44, 3'd2}: bits = 8'b01100110;
            {8'h44, 3'd3}: bits = 8'b01100110;
            {8'h44, 3'd4}: bits = 8'b01100110;
            {8'h44, 3'd5}: bits = 8'b01101100;
            {8'h44, 3'd6}: bits = 8'b01111000;
            {8'h44, 3'd7}: bits = 8'b00000000;
            // 'E' (0x45)
            {8'h45, 3'd0}: bits = 8'b01111110;
            {8'h45, 3'd1}: bits = 8'b01100000;
            {8'h45, 3'd2}: bits = 8'b01100000;
            {8'h45, 3'd3}: bits = 8'b01111100;
            {8'h45, 3'd4}: bits = 8'b01100000;
            {8'h45, 3'd5}: bits = 8'b01100000;
            {8'h45, 3'd6}: bits = 8'b01111110;
            {8'h45, 3'd7}: bits = 8'b00000000;
            // 'F' (0x46)
            {8'h46, 3'd0}: bits = 8'b01111110;
            {8'h46, 3'd1}: bits = 8'b01100000;
            {8'h46, 3'd2}: bits = 8'b01100000;
            {8'h46, 3'd3}: bits = 8'b01111100;
            {8'h46, 3'd4}: bits = 8'b01100000;
            {8'h46, 3'd5}: bits = 8'b01100000;
            {8'h46, 3'd6}: bits = 8'b01100000;
            {8'h46, 3'd7}: bits = 8'b00000000;
            // 'G' (0x47)
            {8'h47, 3'd0}: bits = 8'b00111100;
            {8'h47, 3'd1}: bits = 8'b01100110;
            {8'h47, 3'd2}: bits = 8'b01100000;
            {8'h47, 3'd3}: bits = 8'b01101110;
            {8'h47, 3'd4}: bits = 8'b01100110;
            {8'h47, 3'd5}: bits = 8'b01100110;
            {8'h47, 3'd6}: bits = 8'b00111110;
            {8'h47, 3'd7}: bits = 8'b00000000;
            // 'H' (0x48)
            {8'h48, 3'd0}: bits = 8'b01100110;
            {8'h48, 3'd1}: bits = 8'b01100110;
            {8'h48, 3'd2}: bits = 8'b01100110;
            {8'h48, 3'd3}: bits = 8'b01111110;
            {8'h48, 3'd4}: bits = 8'b01100110;
            {8'h48, 3'd5}: bits = 8'b01100110;
            {8'h48, 3'd6}: bits = 8'b01100110;
            {8'h48, 3'd7}: bits = 8'b00000000;
            // 'I' (0x49)
            {8'h49, 3'd0}: bits = 8'b00111100;
            {8'h49, 3'd1}: bits = 8'b00011000;
            {8'h49, 3'd2}: bits = 8'b00011000;
            {8'h49, 3'd3}: bits = 8'b00011000;
            {8'h49, 3'd4}: bits = 8'b00011000;
            {8'h49, 3'd5}: bits = 8'b00011000;
            {8'h49, 3'd6}: bits = 8'b00111100;
            {8'h49, 3'd7}: bits = 8'b00000000;
            // 'K' (0x4B)
            {8'h4B, 3'd0}: bits = 8'b01100110;
            {8'h4B, 3'd1}: bits = 8'b01101100;
            {8'h4B, 3'd2}: bits = 8'b01111000;
            {8'h4B, 3'd3}: bits = 8'b01110000;
            {8'h4B, 3'd4}: bits = 8'b01111000;
            {8'h4B, 3'd5}: bits = 8'b01101100;
            {8'h4B, 3'd6}: bits = 8'b01100110;
            {8'h4B, 3'd7}: bits = 8'b00000000;
            // 'L' (0x4C)
            {8'h4C, 3'd0}: bits = 8'b01100000;
            {8'h4C, 3'd1}: bits = 8'b01100000;
            {8'h4C, 3'd2}: bits = 8'b01100000;
            {8'h4C, 3'd3}: bits = 8'b01100000;
            {8'h4C, 3'd4}: bits = 8'b01100000;
            {8'h4C, 3'd5}: bits = 8'b01100000;
            {8'h4C, 3'd6}: bits = 8'b01111110;
            {8'h4C, 3'd7}: bits = 8'b00000000;
            // 'M' (0x4D)
            {8'h4D, 3'd0}: bits = 8'b01100011;
            {8'h4D, 3'd1}: bits = 8'b01110111;
            {8'h4D, 3'd2}: bits = 8'b01111111;
            {8'h4D, 3'd3}: bits = 8'b01101011;
            {8'h4D, 3'd4}: bits = 8'b01100011;
            {8'h4D, 3'd5}: bits = 8'b01100011;
            {8'h4D, 3'd6}: bits = 8'b01100011;
            {8'h4D, 3'd7}: bits = 8'b00000000;
            // 'N' (0x4E)
            {8'h4E, 3'd0}: bits = 8'b01100110;
            {8'h4E, 3'd1}: bits = 8'b01110110;
            {8'h4E, 3'd2}: bits = 8'b01111110;
            {8'h4E, 3'd3}: bits = 8'b01101110;
            {8'h4E, 3'd4}: bits = 8'b01100110;
            {8'h4E, 3'd5}: bits = 8'b01100110;
            {8'h4E, 3'd6}: bits = 8'b01100110;
            {8'h4E, 3'd7}: bits = 8'b00000000;
            // 'O' (0x4F)
            {8'h4F, 3'd0}: bits = 8'b00111100;
            {8'h4F, 3'd1}: bits = 8'b01100110;
            {8'h4F, 3'd2}: bits = 8'b01100110;
            {8'h4F, 3'd3}: bits = 8'b01100110;
            {8'h4F, 3'd4}: bits = 8'b01100110;
            {8'h4F, 3'd5}: bits = 8'b01100110;
            {8'h4F, 3'd6}: bits = 8'b00111100;
            {8'h4F, 3'd7}: bits = 8'b00000000;
            // 'P' (0x50)
            {8'h50, 3'd0}: bits = 8'b01111100;
            {8'h50, 3'd1}: bits = 8'b01100110;
            {8'h50, 3'd2}: bits = 8'b01100110;
            {8'h50, 3'd3}: bits = 8'b01111100;
            {8'h50, 3'd4}: bits = 8'b01100000;
            {8'h50, 3'd5}: bits = 8'b01100000;
            {8'h50, 3'd6}: bits = 8'b01100000;
            {8'h50, 3'd7}: bits = 8'b00000000;
            // 'R' (0x52)
            {8'h52, 3'd0}: bits = 8'b01111100;
            {8'h52, 3'd1}: bits = 8'b01100110;
            {8'h52, 3'd2}: bits = 8'b01100110;
            {8'h52, 3'd3}: bits = 8'b01111100;
            {8'h52, 3'd4}: bits = 8'b01111000;
            {8'h52, 3'd5}: bits = 8'b01101100;
            {8'h52, 3'd6}: bits = 8'b01100110;
            {8'h52, 3'd7}: bits = 8'b00000000;
            // 'S' (0x53)
            {8'h53, 3'd0}: bits = 8'b00111100;
            {8'h53, 3'd1}: bits = 8'b01100110;
            {8'h53, 3'd2}: bits = 8'b01100000;
            {8'h53, 3'd3}: bits = 8'b00111100;
            {8'h53, 3'd4}: bits = 8'b00000110;
            {8'h53, 3'd5}: bits = 8'b01100110;
            {8'h53, 3'd6}: bits = 8'b00111100;
            {8'h53, 3'd7}: bits = 8'b00000000;
            // 'T' (0x54)
            {8'h54, 3'd0}: bits = 8'b01111110;
            {8'h54, 3'd1}: bits = 8'b00011000;
            {8'h54, 3'd2}: bits = 8'b00011000;
            {8'h54, 3'd3}: bits = 8'b00011000;
            {8'h54, 3'd4}: bits = 8'b00011000;
            {8'h54, 3'd5}: bits = 8'b00011000;
            {8'h54, 3'd6}: bits = 8'b00011000;
            {8'h54, 3'd7}: bits = 8'b00000000;
            // 'U' (0x55)
            {8'h55, 3'd0}: bits = 8'b01100110;
            {8'h55, 3'd1}: bits = 8'b01100110;
            {8'h55, 3'd2}: bits = 8'b01100110;
            {8'h55, 3'd3}: bits = 8'b01100110;
            {8'h55, 3'd4}: bits = 8'b01100110;
            {8'h55, 3'd5}: bits = 8'b01100110;
            {8'h55, 3'd6}: bits = 8'b00111100;
            {8'h55, 3'd7}: bits = 8'b00000000;
            // 'V' (0x56)
            {8'h56, 3'd0}: bits = 8'b01100110;
            {8'h56, 3'd1}: bits = 8'b01100110;
            {8'h56, 3'd2}: bits = 8'b01100110;
            {8'h56, 3'd3}: bits = 8'b01100110;
            {8'h56, 3'd4}: bits = 8'b00111100;
            {8'h56, 3'd5}: bits = 8'b00011000;
            {8'h56, 3'd6}: bits = 8'b00011000;
            {8'h56, 3'd7}: bits = 8'b00000000;
            // 'X' (0x58)
            {8'h58, 3'd0}: bits = 8'b01100110;
            {8'h58, 3'd1}: bits = 8'b01100110;
            {8'h58, 3'd2}: bits = 8'b00111100;
            {8'h58, 3'd3}: bits = 8'b00011000;
            {8'h58, 3'd4}: bits = 8'b00111100;
            {8'h58, 3'd5}: bits = 8'b01100110;
            {8'h58, 3'd6}: bits = 8'b01100110;
            {8'h58, 3'd7}: bits = 8'b00000000;
            // 'Y' (0x59)
            {8'h59, 3'd0}: bits = 8'b01100110;
            {8'h59, 3'd1}: bits = 8'b01100110;
            {8'h59, 3'd2}: bits = 8'b00111100;
            {8'h59, 3'd3}: bits = 8'b00011000;
            {8'h59, 3'd4}: bits = 8'b00011000;
            {8'h59, 3'd5}: bits = 8'b00011000;
            {8'h59, 3'd6}: bits = 8'b00011000;
            {8'h59, 3'd7}: bits = 8'b00000000;
            // 'Z' (0x5A)
            {8'h5A, 3'd0}: bits = 8'b01111110;
            {8'h5A, 3'd1}: bits = 8'b00000110;
            {8'h5A, 3'd2}: bits = 8'b00001100;
            {8'h5A, 3'd3}: bits = 8'b00011000;
            {8'h5A, 3'd4}: bits = 8'b00110000;
            {8'h5A, 3'd5}: bits = 8'b01100000;
            {8'h5A, 3'd6}: bits = 8'b01111110;
            {8'h5A, 3'd7}: bits = 8'b00000000;
            // '-' (0x2D)
            {8'h2D, 3'd3}: bits = 8'b00111100;
            // '.' (0x2E)
            {8'h2E, 3'd5}: bits = 8'b00011000;
            {8'h2E, 3'd6}: bits = 8'b00011000;
            // ':' (0x3A)
            {8'h3A, 3'd2}: bits = 8'b00011000;
            {8'h3A, 3'd5}: bits = 8'b00011000;
            default:       bits = 8'b00000000;
        endcase
    end
endmodule

module lpr_hdmi_osd (
    input  wire        video_clk,      // 74 MHz (1280x720@60Hz)
    input  wire        rst_n,

    // Framebuffer Port B (320x240 RGB332 fallback / HIL mode)
    output reg  [16:0] fb_rd_addr_o,
    input  wire [7:0]  fb_rd_data_i,

    // Native 1280x720 RGB565 HD DDR3 Video Stream (1-cycle latency from hd_rd_en_o)
    output wire        hd_vs_o,
    output wire        hd_rd_en_o,
    input  wire [15:0] hd_pix_data_i,
    input  wire        hd_ready_i,
    input  wire [1:0]  sharp_profile_i, // native, 1/8, 1/4

    // Control & Status (quasi-static / latched on VSYNC)
    input  wire        osd_en_i,
    input  wire        tpg_en_i,
    input  wire        cam_active_i,
    input  wire        hil_fb_mode_i,

    // 4 Plate Detection Slots (coords in 320x240, packed flat for Verilog-2001)
    input  wire [2:0]  osd_n_box_i,
    input  wire [35:0] box_x0_flat_i,  // 4 x 9-bit (0..319)
    input  wire [31:0] box_y0_flat_i,  // 4 x 8-bit (0..239)
    input  wire [35:0] box_x1_flat_i,  // 4 x 9-bit
    input  wire [31:0] box_y1_flat_i,  // 4 x 8-bit
    input  wire [15:0] box_len_flat_i, // 4 x 4-bit text length (0..12)
    input  wire [383:0] box_txt_flat_i,// 4 x 12 x 8-bit ASCII

    // RGB888 + Sync outputs to DVI_TX_Top
    output reg         rgb_vs_o,
    output reg         rgb_hs_o,
    output reg         rgb_de_o,
    output reg  [7:0]  rgb_r_o,
    output reg  [7:0]  rgb_g_o,
    output reg  [7:0]  rgb_b_o
);
    // -------------------------------------------------------------------------
    // 1. 1280x720@60Hz VESA Timing Generator (exact full-width counters)
    // -------------------------------------------------------------------------
    localparam [11:0] H_ACTIVE = 12'd1280;
    localparam [11:0] H_FP     = 12'd110;
    localparam [11:0] H_SYNC   = 12'd40;
    localparam [11:0] H_BP     = 12'd220;
    localparam [11:0] H_START  = H_FP + H_SYNC + H_BP; // 370
    localparam [11:0] H_TOTAL  = 12'd1650;

    localparam [11:0] V_ACTIVE = 12'd720;
    localparam [11:0] V_FP     = 12'd5;
    localparam [11:0] V_SYNC   = 12'd5;
    localparam [11:0] V_BP     = 12'd20;
    localparam [11:0] V_START  = V_FP + V_SYNC + V_BP; // 30
    localparam [11:0] V_TOTAL  = 12'd750;

    reg [11:0] h_cnt, v_cnt;
    reg [10:0] vx;        // 0..1279
    reg [9:0]  vy;        // 0..719
    reg [7:0]  y_fb;      // 0..239 (vy / 3, zero divider)
    reg [1:0]  y_mod3;

    wire hs_w = (h_cnt >= H_FP) && (h_cnt < (H_FP + H_SYNC));
    wire vs_w = (v_cnt >= V_FP) && (v_cnt < (V_FP + V_SYNC));
    wire de_w = (h_cnt >= H_START) && (v_cnt >= V_START);

    // The 3x3 filter emits the center one column and one line behind
    // its input. Fetch the HD raster one column and line ahead of the
    // output. Feed one extra row/column to flush the unfiltered borders.
    wire hd_feed_de = (h_cnt >= H_START - 12'd1) && (v_cnt >= V_START - 12'd1);
    assign hd_vs_o    = vs_w;
    assign hd_rd_en_o = hd_feed_de && (h_cnt < H_TOTAL - 12'd1) && (v_cnt < V_TOTAL - 12'd1);

    always @(posedge video_clk or negedge rst_n) begin
        if (!rst_n) begin
            h_cnt  <= 12'd0;
            v_cnt  <= 12'd0;
            vx     <= 11'd0;
            vy     <= 10'd0;
            y_fb   <= 8'd0;
            y_mod3 <= 2'd0;
        end else begin
            if (h_cnt == H_TOTAL - 12'd1) begin
                h_cnt <= 12'd0;
                if (v_cnt == V_TOTAL - 12'd1) begin
                    v_cnt  <= 12'd0;
                    vy     <= 10'd0;
                    y_fb   <= 8'd0;
                    y_mod3 <= 2'd0;
                end else begin
                    v_cnt <= v_cnt + 12'd1;
                    if (v_cnt >= V_START) begin
                        vy <= vy + 10'd1;
                        if (y_mod3 == 2'd2) begin
                            y_mod3 <= 2'd0;
                            if (y_fb < 8'd239) y_fb <= y_fb + 8'd1;
                        end else begin
                            y_mod3 <= y_mod3 + 2'd1;
                        end
                    end else begin
                        vy     <= 10'd0;
                        y_fb   <= 8'd0;
                        y_mod3 <= 2'd0;
                    end
                end
            end else begin
                h_cnt <= h_cnt + 12'd1;
            end

            if (h_cnt >= H_START - 12'd1 && h_cnt < H_TOTAL - 12'd1) begin
                vx <= h_cnt - (H_START - 12'd1);
            end else begin
                vx <= 11'd0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. Latch OSD State cleanly on VSYNC rising edge (0 mid-frame tearing)
    // -------------------------------------------------------------------------
    reg        vs_prev;
    reg        s_osd_en, s_use_tpg, s_cam_act, s_hil_mod, s_use_hd;
    reg [1:0]  sharp_sync1, sharp_sync2, s_sharp_profile;
    reg [2:0]  s_n_box;
    reg [10:0] sx0 [0:3];
    reg [10:0] sx1 [0:3];
    reg [9:0]  sy0 [0:3];
    reg [9:0]  sy1 [0:3];
    reg [9:0]  sly [0:3];   // pre-computed label Y on VSYNC (0 logic levels per pixel)
    reg [10:0] slx1[0:3];   // pre-computed label right X on VSYNC
    reg [3:0]  slen [0:3];
    reg [95:0] stxt [0:3];  // 12 x 8-bit ASCII per slot

    wire [9:0] ny0_0 = {1'b0, box_y0_flat_i[7:0],   1'b0} + {2'b00, box_y0_flat_i[7:0]};
    wire [9:0] ny0_1 = {1'b0, box_y0_flat_i[15:8],  1'b0} + {2'b00, box_y0_flat_i[15:8]};
    wire [9:0] ny0_2 = {1'b0, box_y0_flat_i[23:16], 1'b0} + {2'b00, box_y0_flat_i[23:16]};
    wire [9:0] ny0_3 = {1'b0, box_y0_flat_i[31:24], 1'b0} + {2'b00, box_y0_flat_i[31:24]};
    wire [9:0] ny1_0 = {1'b0, box_y1_flat_i[7:0],   1'b0} + {2'b00, box_y1_flat_i[7:0]};
    wire [9:0] ny1_1 = {1'b0, box_y1_flat_i[15:8],  1'b0} + {2'b00, box_y1_flat_i[15:8]};
    wire [9:0] ny1_2 = {1'b0, box_y1_flat_i[23:16], 1'b0} + {2'b00, box_y1_flat_i[23:16]};
    wire [9:0] ny1_3 = {1'b0, box_y1_flat_i[31:24], 1'b0} + {2'b00, box_y1_flat_i[31:24]};

    integer bi;
    always @(posedge video_clk or negedge rst_n) begin
        if (!rst_n) begin
            vs_prev   <= 1'b0;
            s_osd_en  <= 1'b1;
            s_use_tpg <= 1'b1;
            s_cam_act <= 1'b0;
            s_hil_mod <= 1'b0;
            s_use_hd  <= 1'b0;
            sharp_sync1 <= 2'd2;
            sharp_sync2 <= 2'd2;
            s_sharp_profile <= 2'd2;
            s_n_box   <= 3'd0;
            for (bi = 0; bi < 4; bi = bi + 1) begin
                sx0[bi]  <= 11'd0;
                sx1[bi]  <= 11'd0;
                sy0[bi]  <= 10'd0;
                sy1[bi]  <= 10'd0;
                sly[bi]  <= 10'd0;
                slx1[bi] <= 11'd0;
                slen[bi] <= 4'd0;
                stxt[bi] <= 96'd0;
            end
        end else begin
            vs_prev <= vs_w;
            sharp_sync1 <= sharp_profile_i;
            sharp_sync2 <= sharp_sync1;
            // HCLK publishes shortly after the rising edge. At the falling
            // edge the sample has crossed both synchronizer stages.
            if (!vs_w && vs_prev)
                s_sharp_profile <= sharp_sync2;
            if (vs_w && !vs_prev) begin
                s_osd_en  <= osd_en_i;
                s_cam_act <= cam_active_i;
                s_hil_mod <= hil_fb_mode_i;
                s_use_tpg <= tpg_en_i || ((!cam_active_i) && (!hil_fb_mode_i));
                s_use_hd  <= cam_active_i && hd_ready_i && (!hil_fb_mode_i) && (!tpg_en_i);
                s_n_box   <= (osd_n_box_i > 3'd4) ? 3'd4 : osd_n_box_i;
                // Scale 320x240 -> 1280x720 (x * 4, y * 3) + precompute label bounds
                sx0[0] <= {box_x0_flat_i[8:0],   2'b00};
                sx0[1] <= {box_x0_flat_i[17:9],  2'b00};
                sx0[2] <= {box_x0_flat_i[26:18], 2'b00};
                sx0[3] <= {box_x0_flat_i[35:27], 2'b00};

                sx1[0] <= {box_x1_flat_i[8:0],   2'b00};
                sx1[1] <= {box_x1_flat_i[17:9],  2'b00};
                sx1[2] <= {box_x1_flat_i[26:18], 2'b00};
                sx1[3] <= {box_x1_flat_i[35:27], 2'b00};

                sy0[0] <= ny0_0; sy0[1] <= ny0_1; sy0[2] <= ny0_2; sy0[3] <= ny0_3;
                sy1[0] <= ny1_0; sy1[1] <= ny1_1; sy1[2] <= ny1_2; sy1[3] <= ny1_3;

                sly[0] <= (ny0_0 >= 10'd52) ? (ny0_0 - 10'd22) : (ny1_0 + 10'd4);
                sly[1] <= (ny0_1 >= 10'd52) ? (ny0_1 - 10'd22) : (ny1_1 + 10'd4);
                sly[2] <= (ny0_2 >= 10'd52) ? (ny0_2 - 10'd22) : (ny1_2 + 10'd4);
                sly[3] <= (ny0_3 >= 10'd52) ? (ny0_3 - 10'd22) : (ny1_3 + 10'd4);

                slx1[0] <= {box_x0_flat_i[8:0],   2'b00} + {3'd0, box_len_flat_i[3:0],   4'd0} + 11'd8;
                slx1[1] <= {box_x0_flat_i[17:9],  2'b00} + {3'd0, box_len_flat_i[7:4],   4'd0} + 11'd8;
                slx1[2] <= {box_x0_flat_i[26:18], 2'b00} + {3'd0, box_len_flat_i[11:8],  4'd0} + 11'd8;
                slx1[3] <= {box_x0_flat_i[35:27], 2'b00} + {3'd0, box_len_flat_i[15:12], 4'd0} + 11'd8;

                slen[0] <= box_len_flat_i[3:0];
                slen[1] <= box_len_flat_i[7:4];
                slen[2] <= box_len_flat_i[11:8];
                slen[3] <= box_len_flat_i[15:12];

                stxt[0] <= box_txt_flat_i[95:0];
                stxt[1] <= box_txt_flat_i[191:96];
                stxt[2] <= box_txt_flat_i[287:192];
                stxt[3] <= box_txt_flat_i[383:288];
            end
        end
    end

    // -------------------------------------------------------------------------
    // 3. Stage 1: Drive Framebuffer Read Address + Pipeline Coordinates
    // -------------------------------------------------------------------------
    wire [16:0] y_fb_mul320 = ({9'd0, y_fb} << 8) + ({9'd0, y_fb} << 6);

    reg        hs_d1, vs_d1, de_d1;
    reg        hs_d2, vs_d2, de_d2;
    reg [10:0] vx_d1, vx_d2;
    reg [9:0]  vy_d1, vy_d2;
    reg        hd_feed_d1;
    reg [10:0] hd_x_d1;
    reg [9:0]  hd_y_d1;

    always @(posedge video_clk or negedge rst_n) begin
        if (!rst_n) begin
            fb_rd_addr_o <= 17'd0;
            hs_d1 <= 1'b0; vs_d1 <= 1'b0; de_d1 <= 1'b0;
            hs_d2 <= 1'b0; vs_d2 <= 1'b0; de_d2 <= 1'b0;
            vx_d1 <= 11'd0; vy_d1 <= 10'd0;
            vx_d2 <= 11'd0; vy_d2 <= 10'd0;
            hd_feed_d1 <= 1'b0;
            hd_x_d1 <= 11'd0;
            hd_y_d1 <= 10'd0;
        end else begin
            fb_rd_addr_o <= y_fb_mul320 + {8'd0, vx[10:2]};
            hs_d1 <= hs_w;  vs_d1 <= vs_w;  de_d1 <= de_w;
            vx_d1 <= vx;    vy_d1 <= vy;
            hs_d2 <= hs_d1; vs_d2 <= vs_d1; de_d2 <= de_d1;
            vx_d2 <= vx_d1; vy_d2 <= vy_d1;
            hd_feed_d1 <= hd_feed_de;
            hd_x_d1 <= h_cnt[10:0] - (H_START[10:0] - 11'd1);
            hd_y_d1 <= v_cnt[9:0] - (V_START[9:0] - 10'd1);
        end
    end

    // -------------------------------------------------------------------------
    // 4. Stage 2 (at vx_d2, vy_d2): Base Video + Box Border + Label Font Query
    // -------------------------------------------------------------------------
    // Expand RGB332 -> RGB888
    wire [2:0] fb_r3 = fb_rd_data_i[7:5];
    wire [2:0] fb_g3 = fb_rd_data_i[4:2];
    wire [1:0] fb_b2 = fb_rd_data_i[1:0];
    wire [7:0] cam_r = {fb_r3, fb_r3, fb_r3[2:1]};
    wire [7:0] cam_g = {fb_g3, fb_g3, fb_g3[2:1]};
    wire [7:0] cam_b = {fb_b2, fb_b2, fb_b2, fb_b2};

    // SMPTE-style 8-bar color test pattern (when no camera & not in HIL mode)
    reg [7:0] tpg_r, tpg_g, tpg_b;
    always @(*) begin
        case (vx_d2[10:8])
            3'd0: begin tpg_r = 8'd200; tpg_g = 8'd200; tpg_b = 8'd200; end // White
            3'd1: begin tpg_r = 8'd200; tpg_g = 8'd200; tpg_b = 8'd30;  end // Yellow
            3'd2: begin tpg_r = 8'd30;  tpg_g = 8'd200; tpg_b = 8'd200; end // Cyan
            3'd3: begin tpg_r = 8'd30;  tpg_g = 8'd200; tpg_b = 8'd30;  end // Green
            3'd4: begin tpg_r = 8'd200; tpg_g = 8'd30;  tpg_b = 8'd200; end // Magenta
            default: begin tpg_r = 8'd30; tpg_g = 8'd60; tpg_b = 8'd180; end // Blue
        endcase
    end

    wire [7:0] base_r = s_use_tpg ? tpg_r : cam_r;
    wire [7:0] base_g = s_use_tpg ? tpg_g : cam_g;
    wire [7:0] base_b = s_use_tpg ? tpg_b : cam_b;

    // Bounding box borders (4 px thick) & label regions (16x16 glyphs, 2x scale)
    reg       hit_box_border;
    reg       hit_label_bg;
    reg [7:0] osd_ascii;
    reg [2:0] osd_row;
    reg [2:0] osd_col;
    reg       in_hud_bar;
    reg       is_hud_char;

    // Helper: pick character idx (0..11) from 96-bit packed string
    function [7:0] pick_char96;
        input [95:0] s;
        input [3:0]  idx;
        begin
            case (idx)
                4'd0:  pick_char96 = s[7:0];
                4'd1:  pick_char96 = s[15:8];
                4'd2:  pick_char96 = s[23:16];
                4'd3:  pick_char96 = s[31:24];
                4'd4:  pick_char96 = s[39:32];
                4'd5:  pick_char96 = s[47:40];
                4'd6:  pick_char96 = s[55:48];
                4'd7:  pick_char96 = s[63:56];
                4'd8:  pick_char96 = s[71:64];
                4'd9:  pick_char96 = s[79:72];
                4'd10: pick_char96 = s[87:80];
                4'd11: pick_char96 = s[95:88];
                default: pick_char96 = 8'h20;
            endcase
        end
    endfunction

    // Top HUD status text (24 chars at 16x16 = 384 px wide, vy in 8..23)
    reg [7:0] hud_char;
    wire [5:0] hud_cidx = vx_d2[9:4]; // vx / 16
    always @(*) begin
        case (hud_cidx)
            6'd1:  hud_char = "L";
            6'd2:  hud_char = "P";
            6'd3:  hud_char = "R";
            6'd4:  hud_char = " ";
            6'd5:  hud_char = "A";
            6'd6:  hud_char = "E";
            6'd7:  hud_char = "3";
            6'd8:  hud_char = "5";
            6'd9:  hud_char = "0";
            6'd10: hud_char = " ";
            6'd11: hud_char = "F";
            6'd12: hud_char = "P";
            6'd13: hud_char = "G";
            6'd14: hud_char = "A";
            6'd15: hud_char = " ";
            6'd16: hud_char = "-";
            6'd17: hud_char = " ";
            6'd18: hud_char = s_use_hd ? "7" : (s_cam_act ? "C" : (s_hil_mod ? "H" : "N"));
            6'd19: hud_char = s_use_hd ? "2" : (s_cam_act ? "A" : (s_hil_mod ? "I" : "O"));
            6'd20: hud_char = s_use_hd ? "0" : (s_cam_act ? "M" : (s_hil_mod ? "L" : " "));
            6'd21: hud_char = s_use_hd ? "P" : (s_cam_act ? " " : (s_hil_mod ? " " : "C"));
            6'd22: hud_char = s_use_hd ? " " : (s_cam_act ? "L" : (s_hil_mod ? "O" : "A"));
            6'd23: hud_char = s_use_hd ? "H" : (s_cam_act ? "I" : (s_hil_mod ? "K" : "M"));
            6'd24: hud_char = s_use_hd ? "D" : (s_cam_act ? "V" : " ");
            6'd25: hud_char = s_use_hd ? " " : (s_cam_act ? "E" : " ");
            default: hud_char = " ";
        endcase
    end

    integer k;
    reg [10:0] dx_k;
    reg [9:0]  dy_k;
    reg [3:0]  cidx_k;
    always @(*) begin
        hit_box_border = 1'b0;
        hit_label_bg   = 1'b0;
        in_hud_bar     = (vy_d2 < 10'd32);
        is_hud_char    = 1'b0;
        osd_ascii      = 8'h20;
        osd_row        = 3'd0;
        osd_col        = 3'd0;
        dx_k           = 11'd0;
        dy_k           = 10'd0;
        cidx_k         = 4'd0;

        // Top HUD text (vy = 8..23, 2x scaled 8x8 -> 16x16)
        if (s_osd_en && in_hud_bar && (vy_d2 >= 10'd8) && (vy_d2 < 10'd24) && (vx_d2 < 11'd448)) begin
            is_hud_char = 1'b1;
            osd_ascii   = hud_char;
            osd_row     = vy_d2[3:1] - 3'd4; // (vy_d2 - 8) >> 1
            osd_col     = vx_d2[3:1];
        end

        // Plate boxes & labels
        if (s_osd_en && !in_hud_bar) begin
            for (k = 0; k < 4; k = k + 1) begin
                if (k < s_n_box) begin
                    // 4-pixel-thick rectangle border
                    if ((vx_d2 >= sx0[k]) && (vx_d2 <= sx1[k]) &&
                        (vy_d2 >= sy0[k]) && (vy_d2 <= sy1[k])) begin
                        if ((vx_d2 < (sx0[k] + 11'd4)) || ((vx_d2 + 11'd4) > sx1[k]) ||
                            (vy_d2 < (sy0[k] + 10'd4)) || ((vy_d2 + 10'd4) > sy1[k])) begin
                            hit_box_border = 1'b1;
                        end
                    end
                    // Label tag: uses pre-computed sly[k] & slx1[k] (cuts 18 logic levels!)
                    if ((slen[k] != 4'd0) &&
                        (vx_d2 >= sx0[k]) && (vx_d2 < slx1[k]) &&
                        (vy_d2 >= sly[k]) && (vy_d2 < (sly[k] + 10'd20))) begin
                        hit_label_bg = 1'b1;
                        dx_k = vx_d2 - sx0[k];
                        dy_k = vy_d2 - sly[k];
                        if ((dx_k >= 11'd4) && (dy_k >= 10'd2) && (dy_k < 10'd18)) begin
                            cidx_k = (dx_k - 11'd4) >> 4;
                            if (cidx_k < slen[k]) begin
                                osd_ascii = pick_char96(stxt[k], cidx_k);
                                osd_row   = (dy_k - 10'd2) >> 1;
                                osd_col   = (dx_k - 11'd4) >> 1;
                            end
                        end
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4b. Stage 2b Pipeline Register (splits box/char decode from Font ROM -> >140 MHz)
    // -------------------------------------------------------------------------
    reg       hs_d3, vs_d3, de_d3;
    reg [7:0] base_r_d3, base_g_d3, base_b_d3;
    reg       hit_box_d3, hit_lbl_d3, in_hud_d3, is_hud_d3;
    reg [7:0] osd_ascii_d3;
    reg [2:0] osd_row_d3, osd_col_d3;

    always @(posedge video_clk or negedge rst_n) begin
        if (!rst_n) begin
            hs_d3 <= 1'b0; vs_d3 <= 1'b0; de_d3 <= 1'b0;
            base_r_d3 <= 8'd0; base_g_d3 <= 8'd0; base_b_d3 <= 8'd0;
            hit_box_d3 <= 1'b0; hit_lbl_d3 <= 1'b0; in_hud_d3 <= 1'b0; is_hud_d3 <= 1'b0;
            osd_ascii_d3 <= 8'h20; osd_row_d3 <= 3'd0; osd_col_d3 <= 3'd0;
        end else begin
            hs_d3        <= hs_d2;
            vs_d3        <= vs_d2;
            de_d3        <= de_d2;
            base_r_d3    <= base_r;
            base_g_d3    <= base_g;
            base_b_d3    <= base_b;
            hit_box_d3   <= hit_box_border;
            hit_lbl_d3   <= hit_label_bg;
            in_hud_d3    <= in_hud_bar;
            is_hud_d3    <= is_hud_char;
            osd_ascii_d3 <= osd_ascii;
            osd_row_d3   <= osd_row;
            osd_col_d3   <= osd_col;
        end
    end

    wire [7:0] font_bits;
    lpr_font8x8_rom u_font (
        .ascii (osd_ascii_d3),
        .row   (osd_row_d3),
        .bits  (font_bits)
    );
    wire font_pix = font_bits[3'd7 - osd_col_d3];

    // -------------------------------------------------------------------------
    // 4c. Real-Time 1280x720 RGB565 3x3 Unsharp-Mask Sharpening Filter
    //     Input aligned to the prefetched raster in Cycle 1
    //     Output aligned to Cycle 3 (de_d3, hs_d3, vs_d3, hit_*_d3, font_pix)
    // -------------------------------------------------------------------------
    wire [7:0] shp_r8, shp_g8, shp_b8;
    lpr_sharpen_3x3 u_sharpen (
        .clk   (video_clk),
        .rst_n (rst_n),
        .en_i  (s_sharp_profile != 2'd0),
        .soft_i(s_sharp_profile == 2'd1),
        .de_i  (hd_feed_d1 && s_use_hd),
        .vx_i  (hd_x_d1),
        .vy_i  (hd_y_d1),
        .pix_i (hd_pix_data_i),
        .r8_o  (shp_r8),
        .g8_o  (shp_g8),
        .b8_o  (shp_b8)
    );

    wire [7:0] vid_r_d3 = s_use_hd ? shp_r8 : base_r_d3;
    wire [7:0] vid_g_d3 = s_use_hd ? shp_g8 : base_g_d3;
    wire [7:0] vid_b_d3 = s_use_hd ? shp_b8 : base_b_d3;

    // -------------------------------------------------------------------------
    // 5. Stage 3: Final RGB Compositor Output Register (clean >140 MHz timing)
    // -------------------------------------------------------------------------
    always @(posedge video_clk or negedge rst_n) begin
        if (!rst_n) begin
            rgb_vs_o <= 1'b0;
            rgb_hs_o <= 1'b0;
            rgb_de_o <= 1'b0;
            rgb_r_o  <= 8'd0;
            rgb_g_o  <= 8'd0;
            rgb_b_o  <= 8'd0;
        end else begin
            rgb_vs_o <= vs_d3;
            rgb_hs_o <= hs_d3;
            rgb_de_o <= de_d3;
            if (!de_d3) begin
                rgb_r_o <= 8'd0;
                rgb_g_o <= 8'd0;
                rgb_b_o <= 8'd0;
            end else if (s_osd_en && in_hud_d3) begin
                if (is_hud_d3 && font_pix) begin
                    rgb_r_o <= 8'd240;
                    rgb_g_o <= 8'd255;
                    rgb_b_o <= 8'd80;
                end else begin
                    rgb_r_o <= {2'b00, vid_r_d3[7:2]};
                    rgb_g_o <= {2'b00, vid_g_d3[7:2]} + 8'd12;
                    rgb_b_o <= {2'b00, vid_b_d3[7:2]} + 8'd24;
                end
            end else if (hit_lbl_d3) begin
                if (font_pix) begin
                    rgb_r_o <= 8'd255;
                    rgb_g_o <= 8'd245;
                    rgb_b_o <= 8'd40;
                end else begin
                    rgb_r_o <= 8'd12;
                    rgb_g_o <= 8'd40;
                    rgb_b_o <= 8'd16;
                end
            end else if (hit_box_d3) begin
                rgb_r_o <= 8'd0;
                rgb_g_o <= 8'd255;
                rgb_b_o <= 8'd64;
            end else begin
                rgb_r_o <= vid_r_d3;
                rgb_g_o <= vid_g_d3;
                rgb_b_o <= vid_b_d3;
            end
        end
    end
endmodule
