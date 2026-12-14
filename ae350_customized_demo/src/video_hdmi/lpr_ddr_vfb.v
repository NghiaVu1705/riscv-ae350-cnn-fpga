// =============================================================================
// Module  : lpr_ddr_vfb
// Function: Native 1280x720 RGB565 display buffers and a CPU snapshot in DDR3
//           Buffer Engine sharing Gowin's 256-bit DDR3_Memory_Interface_Top.
//           - Memory layout (Rank 0, completely disjoint from AE350 0x0000_0000):
//               addr[28:0] = {4'b0010, 4'b0000, buf_idx[1:0], beat_idx[15:0], 3'b000}
//               57,600 beats x 256-bit (16 RGB565 pixels/beat) = 1,843,200 B/frame
//           - Camera FIFO 512 words, HDMI FIFO 1024 words
//           - Publish only complete frames and select a display buffer on HDMI VSYNC
// =============================================================================
`timescale 1ns/1ps

module lpr_async_fifo_64 #(
    parameter ADDR_W = 9        // 512 x 64-bit = 2 SDPB (holds 2,048 RGB565 px = 1.6 lines)
) (
    input  wire              wr_clk,
    input  wire              wr_rst_n,
    input  wire              wr_en,
    input  wire [63:0]       wr_data,
    output wire              wr_full,
    output wire [ADDR_W:0]   wr_level,

    input  wire              rd_clk,
    input  wire              rd_rst_n,
    input  wire              rd_en,
    output reg  [63:0]       rd_data,
    output wire              rd_empty,
    output wire [ADDR_W:0]   rd_level
);
    localparam DEPTH = (1 << ADDR_W);
    (* syn_ramstyle = "block_ram" *) reg [63:0] mem [0:DEPTH-1];

    reg [ADDR_W:0] wr_bin, wr_gray;
    reg [ADDR_W:0] rd_bin, rd_gray;
    reg [ADDR_W:0] rd_gray_s1, rd_gray_s2;
    reg [ADDR_W:0] wr_gray_s1, wr_gray_s2;

    // Gray-to-binary helper for fill-level estimation
    function [ADDR_W:0] gray2bin;
        input [ADDR_W:0] g;
        integer i;
        begin
            for (i = 0; i <= ADDR_W; i = i + 1)
                gray2bin[i] = ^(g >> i);
        end
    endfunction

    assign wr_full  = (wr_gray == {~rd_gray_s2[ADDR_W:ADDR_W-1], rd_gray_s2[ADDR_W-2:0]});
    wire [ADDR_W:0] wr_bin_next  = wr_bin + {{ADDR_W{1'b0}}, (wr_en & ~wr_full)};
    wire [ADDR_W:0] wr_gray_next = (wr_bin_next >> 1) ^ wr_bin_next;
    assign wr_level = wr_bin - gray2bin(rd_gray_s2);

    always @(posedge wr_clk or negedge wr_rst_n) begin
        if (!wr_rst_n) begin
            wr_bin     <= {(ADDR_W+1){1'b0}};
            wr_gray    <= {(ADDR_W+1){1'b0}};
            rd_gray_s1 <= {(ADDR_W+1){1'b0}};
            rd_gray_s2 <= {(ADDR_W+1){1'b0}};
        end else begin
            wr_bin     <= wr_bin_next;
            wr_gray    <= wr_gray_next;
            rd_gray_s1 <= rd_gray;
            rd_gray_s2 <= rd_gray_s1;
        end
    end

    always @(posedge wr_clk) begin
        if (wr_en && !wr_full)
            mem[wr_bin[ADDR_W-1:0]] <= wr_data;
    end

    wire [ADDR_W:0] rd_bin_next  = rd_bin + {{ADDR_W{1'b0}}, (rd_en & ~rd_empty)};
    wire [ADDR_W:0] rd_gray_next = (rd_bin_next >> 1) ^ rd_bin_next;
    assign rd_empty = (rd_gray == wr_gray_s2);
    assign rd_level = gray2bin(wr_gray_s2) - rd_bin;

    always @(posedge rd_clk or negedge rd_rst_n) begin
        if (!rd_rst_n) begin
            rd_bin     <= {(ADDR_W+1){1'b0}};
            rd_gray    <= {(ADDR_W+1){1'b0}};
            wr_gray_s1 <= {(ADDR_W+1){1'b0}};
            wr_gray_s2 <= {(ADDR_W+1){1'b0}};
        end else begin
            rd_bin     <= rd_bin_next;
            rd_gray    <= rd_gray_next;
            wr_gray_s1 <= wr_gray;
            wr_gray_s2 <= wr_gray_s1;
        end
    end

    always @(posedge rd_clk) begin
        if (rd_en && !rd_empty)
            rd_data <= mem[rd_bin[ADDR_W-1:0]];
    end
endmodule


module lpr_ddr_vfb #(
    parameter [15:0] FRAME_BEATS = 16'd57600 // 1280 * 720 / 16 pixels per 256-bit beat
) (
    // -------------------------------------------------------------------------
    // Camera Write Side (cmos_pclk domain, 1280x720 RGB565)
    // -------------------------------------------------------------------------
    input  wire         cam_clk,
    input  wire         cam_rst_n,
    input  wire         cam_vsync,      // rising edge = start of new frame
    input  wire         cam_frame_bad,  // completed frame geometry sampled on cam_vsync
    input  wire         cam_pix_vld,    // 1 pixel strobe (16-bit RGB565)
    input  wire [15:0]  cam_pix_data,

    // -------------------------------------------------------------------------
    // HDMI Read Side (video_clk = 74.17 MHz domain, 1280x720 RGB565)
    // -------------------------------------------------------------------------
    input  wire         vid_clk,
    input  wire         vid_rst_n,
    input  wire         vid_vsync,      // rising edge = start of HDMI frame blanking
    input  wire         vid_de,         // active display pixel request (1280x720)
    output reg  [15:0]  vid_pix_data,   // 1-cycle latency aligned with vid_de_d1
    output wire         hd_ready_o,     // 1 once >=1 full HD frame is stored in DDR3
    output reg          cam_drop_o,     // sticky, ddr_clk domain
    output reg          vid_underflow_o,// sticky, vid_clk domain
    output wire         vfb_urgent,     // video is close to exhausting FIFO headroom

    // -------------------------------------------------------------------------
    // DDR3 Arbiter Side (ddr_clk = 100 MHz domain, 256-bit UI)
    // -------------------------------------------------------------------------
    input  wire         ddr_clk,
    input  wire         ddr_rst_n,      // high only after init_calib_complete
    input  wire         snapshot_req_i, // level request synchronized to ddr_clk
    output reg          snapshot_valid_o,
    output reg  [1:0]   snapshot_bank_o,
    output reg  [7:0]   snapshot_seq_o,

    // Read burst request/grant (Lane 1, combinational valid/ready handshake to DDR3)
    output wire         vfb_rd_req,
    input  wire         vfb_rd_grant,   // 1 while arbiter grants DDR3 to VFB read
    output reg          vfb_rd_done,    // 1-cycle pulse when burst + all rd_data finished
    output wire         vfb_rd_cmd_en,
    output wire [28:0]  vfb_rd_addr,
    input  wire         ddr_cmd_ready,
    input  wire         ddr_rd_valid,   // gated by arbiter to VFB_RD only
    input  wire [255:0] ddr_rd_data,

    // Write burst request/grant (Lane 2, independent cmd & data valid/ready handshakes)
    output wire         vfb_wr_req,
    input  wire         vfb_wr_grant,   // 1 while arbiter grants DDR3 to VFB write
    output reg          vfb_wr_done,    // 1-cycle pulse when burst finished
    output wire         vfb_wr_cmd_en,
    output wire         vfb_wr_dat_en,
    output wire [28:0]  vfb_wr_addr,
    output wire [255:0] vfb_wr_data,
    input  wire         ddr_wr_data_rdy
);
    localparam [4:0]  BURST_BEATS = 5'd4;      // 4 beats = 64 px/burst (low latency + tiny 4x256 buf)

    // =========================================================================
    // 1. Camera Pixel Packer (16-bit -> 64-bit) + Level-Synced VSYNC Reset
    //    - Wait for clean VSYNC pulse after reset before writing.
    //    - Hold Cam FIFO write side in reset during active-HIGH cam_vsync pulse;
    //      ddr_clk synchronizes cam_vsync level and resets read side while idle.
    // =========================================================================
    wire       cam_fifo_full;
    reg        cam_armed;
    reg        cam_vs_prev;
    reg        cam_overflow;
    reg [1:0]  cam_pack_cnt;
    reg [47:0] cam_pack_buf;
    reg        cam_wr_en;
    reg [63:0] cam_wr_data;

    wire       cam_fifo_rst_n = cam_rst_n & ddr_rst_n & (~cam_vsync);

    always @(posedge cam_clk or negedge cam_rst_n) begin
        if (!cam_rst_n) begin
            cam_armed    <= 1'b0;
            cam_vs_prev  <= 1'b0;
            cam_overflow <= 1'b0;
            cam_pack_cnt <= 2'd0;
            cam_pack_buf <= 48'd0;
            cam_wr_en    <= 1'b0;
            cam_wr_data  <= 64'd0;
        end else begin
            cam_wr_en <= 1'b0;
            cam_vs_prev <= cam_vsync;
            if (cam_vs_prev && !cam_vsync)
                cam_overflow <= 1'b0;
            else if (!cam_vsync && cam_wr_en && cam_fifo_full)
                cam_overflow <= 1'b1;
            if (cam_vsync) begin
                cam_armed    <= 1'b1;
                cam_pack_cnt <= 2'd0;
            end else if (cam_armed && cam_pix_vld) begin
                case (cam_pack_cnt)
                    2'd0: begin cam_pack_buf[15:0]  <= cam_pix_data; cam_pack_cnt <= 2'd1; end
                    2'd1: begin cam_pack_buf[31:16] <= cam_pix_data; cam_pack_cnt <= 2'd2; end
                    2'd2: begin cam_pack_buf[47:32] <= cam_pix_data; cam_pack_cnt <= 2'd3; end
                    2'd3: begin
                        cam_wr_data  <= {cam_pix_data, cam_pack_buf};
                        cam_wr_en    <= 1'b1;
                        cam_pack_cnt <= 2'd0;
                    end
                endcase
            end
        end
    end

    // Sync cam_vsync & vid_vsync levels into ddr_clk (both active-HIGH during blanking)
    reg [2:0] cam_vs_sync;
    reg [2:0] vid_vs_sync;
    reg [1:0] cam_bad_sync;
    wire      cam_vs_high      = cam_vs_sync[1];
    wire      cam_vs_ddr_rise  = cam_vs_sync[1] & (~cam_vs_sync[2]);
    wire      vid_vs_high      = vid_vs_sync[1];
    wire      vid_vs_ddr_rise  = vid_vs_sync[1] & (~vid_vs_sync[2]);

    // Forward declarations for FIFO reset gating while bursts finish cleanly
    localparam [2:0] WR_IDLE  = 3'd0;
    localparam [2:0] WR_LOAD0 = 3'd1;
    localparam [2:0] WR_LOAD1 = 3'd2;
    localparam [2:0] WR_LOAD2 = 3'd3;
    localparam [2:0] WR_LOAD3 = 3'd4;
    localparam [2:0] WR_WAIT  = 3'd5;
    localparam [2:0] WR_FIRE  = 3'd6;
    localparam [2:0] WR_END   = 3'd7;

    localparam [1:0] RD_IDLE   = 2'd0;
    localparam [1:0] RD_ACTIVE = 2'd1;
    localparam [1:0] RD_END    = 2'd2;

    reg [2:0] wr_st;
    reg [1:0] rd_st;
    reg       cam_vs_pending;
    reg       vid_vs_pending;

    // =========================================================================
    // 2. Camera Write Async FIFO (cam_clk -> ddr_clk, 512 x 64-bit = 2 SDPB)
    // =========================================================================
    wire        cam_fifo_rd_en;
    wire [63:0] cam_fifo_rd_data;
    wire        cam_fifo_empty;
    wire [9:0]  cam_fifo_rd_lvl;
    wire        cam_rd_rst_n = ddr_rst_n & ~((cam_vs_high | cam_vs_pending) & (wr_st == WR_IDLE));

    lpr_async_fifo_64 #(.ADDR_W(9)) u_cam_wr_fifo (
        .wr_clk   (cam_clk),
        .wr_rst_n (cam_fifo_rst_n),
        .wr_en    (cam_wr_en),
        .wr_data  (cam_wr_data),
        .wr_full  (cam_fifo_full),
        .wr_level (),
        .rd_clk   (ddr_clk),
        .rd_rst_n (cam_rd_rst_n),
        .rd_en    (cam_fifo_rd_en),
        .rd_data  (cam_fifo_rd_data),
        .rd_empty (cam_fifo_empty),
        .rd_level (cam_fifo_rd_lvl)
    );

    // =========================================================================
    // 3. HDMI Read Async FIFO (ddr_clk -> vid_clk, 1024 x 64-bit)
    // =========================================================================
    reg         vid_fifo_wr_en;
    reg  [63:0] vid_fifo_wr_data;
    wire        vid_fifo_full;
    wire [10:0] vid_fifo_wr_lvl;
    wire        vid_fifo_rd_en;
    wire [63:0] vid_fifo_rd_data;
    wire        vid_fifo_empty;
    wire        vid_wr_rst_n = ddr_rst_n & ~((vid_vs_high | vid_vs_pending) & (rd_st == RD_IDLE));
    wire        vid_rd_rst_n = vid_rst_n & ddr_rst_n & (~vid_vsync);

    lpr_async_fifo_64 #(.ADDR_W(10)) u_vid_rd_fifo (
        .wr_clk   (ddr_clk),
        .wr_rst_n (vid_wr_rst_n),
        .wr_en    (vid_fifo_wr_en),
        .wr_data  (vid_fifo_wr_data),
        .wr_full  (vid_fifo_full),
        .wr_level (vid_fifo_wr_lvl),
        .rd_clk   (vid_clk),
        .rd_rst_n (vid_rd_rst_n),
        .rd_en    (vid_fifo_rd_en),
        .rd_data  (vid_fifo_rd_data),
        .rd_empty (vid_fifo_empty),
        .rd_level ()
    );

    // One word is owed at reset. At each group boundary the raster needs
    // another word, and each FIFO pop pays one off. The registered FIFO
    // output is the correct group exactly when all owed words have arrived.
    reg [1:0]  vid_sub_cnt;
    reg [17:0] vid_words_owed;
    wire       vid_word_on_time = (vid_words_owed == 18'd0);
    wire       vid_last_sub = vid_de && (vid_sub_cnt == 2'd3);
    assign     vid_fifo_rd_en = !vid_fifo_empty && (!vid_word_on_time || vid_last_sub);

    always @(posedge vid_clk or negedge vid_rd_rst_n) begin
        if (!vid_rd_rst_n) begin
            vid_sub_cnt    <= 2'd0;
            vid_words_owed <= 18'd1;
            vid_pix_data   <= 16'd0;
        end else begin
            case ({vid_last_sub, vid_fifo_rd_en})
                2'b10:   vid_words_owed <= vid_words_owed + 18'd1;
                2'b01:   vid_words_owed <= vid_words_owed - 18'd1;
                default: ;
            endcase
            if (vid_de) begin
                if (vid_word_on_time)
                    case (vid_sub_cnt)
                        2'd0: vid_pix_data <= vid_fifo_rd_data[15:0];
                        2'd1: vid_pix_data <= vid_fifo_rd_data[31:16];
                        2'd2: vid_pix_data <= vid_fifo_rd_data[47:32];
                        2'd3: vid_pix_data <= vid_fifo_rd_data[63:48];
                    endcase
                vid_sub_cnt <= vid_sub_cnt + 2'd1;
            end
        end
    end

    wire       vid_status_rst_n = vid_rst_n & ddr_rst_n;
    reg [1:0]  hd_valid_vid_sync;
    reg        hd_valid_at_scan;
    always @(posedge vid_clk or negedge vid_status_rst_n) begin
        if (!vid_status_rst_n) begin
            hd_valid_vid_sync  <= 2'b00;
            hd_valid_at_scan   <= 1'b0;
            vid_underflow_o    <= 1'b0;
        end else begin
            hd_valid_vid_sync <= {hd_valid_vid_sync[0], hd_ready_o};
            if (vid_vsync)
                hd_valid_at_scan <= hd_valid_vid_sync[1];
            if (vid_de && hd_valid_at_scan && !vid_word_on_time)
                vid_underflow_o <= 1'b1;
        end
    end

    // =========================================================================
    // 4. Frame ownership and DDR3 burst engines (ddr_clk 100MHz)
    //    buf_wr    : buffer currently written by camera
    //    buf_ready : most recently completed camera frame
    //    buf_rd    : buffer currently read by HDMI
    //    A fourth bank keeps the writer independent of both display and CPU.
    // =========================================================================
    reg [1:0]  buf_wr, buf_ready, buf_rd;
    reg [7:0]  ready_seq;
    reg        cam_frame_ever_done;
    wire       display_swap = vid_vs_pending && (rd_st == RD_IDLE) && !vfb_rd_grant;
    wire [1:0] display_buffer = display_swap ? buf_ready : buf_rd;
    assign     hd_ready_o = cam_frame_ever_done;

    // At most three of four banks are reserved at any frame boundary.
    function [1:0] pick_free_buf;
        input [1:0] ready_bank;
        input [1:0] display_bank;
        input [1:0] pinned_bank;
        begin
            if (ready_bank != 0 && display_bank != 0 && pinned_bank != 0)
                pick_free_buf = 2'd0;
            else if (ready_bank != 1 && display_bank != 1 && pinned_bank != 1)
                pick_free_buf = 2'd1;
            else if (ready_bank != 2 && display_bank != 2 && pinned_bank != 2)
                pick_free_buf = 2'd2;
            else
                pick_free_buf = 2'd3;
        end
    endfunction

    // ----- Camera Write Burst FSM (ddr_clk) -----
    reg [15:0]  wr_beat_idx;
    reg [4:0]   wr_burst_cnt;
    reg [191:0] wr_pack_lo;
    reg [63:0]  wr_pack_hi;
    reg [9:0]   wr_wdog;
    reg         wr_frame_bad;
    reg         wr_complete_at_vsync;
    reg         cam_frame_started;

    // Request a write burst when >= 16 64-bit entries (4 beats = 64 px) are queued
    // OR tail of frame when >= 4 entries exist and we are near frame end
    reg wr_has_burst, wr_has_beat, cam_near_full;
    reg hdmi_has_room, hdmi_near_empty;
    // The FIFO watermarks reserve more than a burst. A registered estimate
    // breaks the Gray decoder/level subtract path before lane arbitration.
    always @(posedge ddr_clk or negedge ddr_rst_n) begin
        if (!ddr_rst_n) begin
            wr_has_burst    <= 1'b0;
            wr_has_beat     <= 1'b0;
            cam_near_full   <= 1'b0;
            hdmi_has_room   <= 1'b0;
            hdmi_near_empty <= 1'b0;
        end else begin
            wr_has_burst    <= (cam_fifo_rd_lvl >= 10'd16);
            wr_has_beat     <= (cam_fifo_rd_lvl >= 10'd4);
            cam_near_full   <= (cam_fifo_rd_lvl >= 10'd384);
            hdmi_has_room   <= (vid_fifo_wr_lvl < 11'd960);
            hdmi_near_empty <= (vid_fifo_wr_lvl < 11'd128);
        end
    end
    wire wr_has_tail = (wr_beat_idx >= (FRAME_BEATS - 16'd4)) && wr_has_beat;
    assign vfb_wr_req = !cam_vs_high && !cam_vs_pending && !wr_frame_bad &&
                        (wr_beat_idx < FRAME_BEATS) && (wr_has_burst || wr_has_tail);

    // Pop 4 consecutive 64-bit words from Cam FIFO per 256-bit DDR3 write beat
    assign cam_fifo_rd_en = (wr_st == WR_LOAD0) || (wr_st == WR_LOAD1) ||
                            (wr_st == WR_LOAD2) || (wr_st == WR_LOAD3);

    // ----- HDMI Read Burst FSM (ddr_clk) -----
    reg [15:0]  rd_beat_idx;
    reg [4:0]   rd_cmd_cnt;
    reg [4:0]   rd_rsp_cnt;
    reg [1:0]   rd_cmd_cool;
    reg [13:0]  rd_wdog;
    reg         rd_timed_out;
    reg         rd_abort;

    // 1-cycle pipeline register on DDR3 read response so c_status never fans out to 1024 FF CEs
    reg         rd_vld_q;
    reg [255:0] rd_dat_q;

    // Compact 4-entry x 256-bit response unpack buffer (only 1,024 FFs, 4:1 mux, 0 BSRAMs)
    reg [255:0] rd_rsp_buf [0:3];
    reg [1:0]   rd_buf_wr_ptr;
    reg [1:0]   rd_buf_rd_ptr;
    reg [2:0]   rd_buf_cnt;
    reg [1:0]   rd_unpack_sub;

    // Fill ahead, but let capture drain first when it is full enough to need
    // service and HDMI still has at least 512 pixels queued.
    wire hdmi_blank_reset = vid_vs_high || vid_vs_pending;
    wire read_burst_open = !hdmi_blank_reset && !rd_timed_out &&
                           (rd_cmd_cnt < BURST_BEATS) && (rd_beat_idx < FRAME_BEATS);
    wire unpack_word = (rd_buf_cnt != 3'd0) && (!vid_fifo_full || hdmi_blank_reset || rd_abort);
    wire rd_push_buf = (rd_st == RD_ACTIVE) && rd_vld_q && (rd_buf_cnt < 3'd4);
    assign vfb_rd_req = !hdmi_blank_reset &&
                        cam_frame_ever_done &&
                        (rd_beat_idx < FRAME_BEATS) &&
                        hdmi_has_room &&
                        (!vfb_wr_req || !cam_near_full || hdmi_near_empty);
    assign vfb_urgent = (vfb_rd_req && hdmi_near_empty) || (vfb_wr_req && cam_near_full);

    // Gowin DDR3_Memory_Interface_Top registers cmd_en -> app_en (+1) -> cmd_ready (+2)
    // and writes gw_cmd0 on app_en & ~(full_r & full_rr). Never assert cmd_en when
    // cmd_ready==0 or wr_data_en when wr_data_rdy==0, and enforce >=2-cycle cooldown.
    wire wr_abort_now = wr_frame_bad || cam_vs_high || cam_vs_pending;
    wire wr_fire_now  = (wr_st == WR_FIRE) && !wr_abort_now && ddr_cmd_ready && ddr_wr_data_rdy;
    assign vfb_wr_cmd_en = wr_fire_now;
    assign vfb_wr_dat_en = wr_fire_now;
    assign vfb_wr_addr   = {4'b0010, 4'b0000, buf_wr, wr_beat_idx, 3'b000};
    assign vfb_wr_data   = {wr_pack_hi, wr_pack_lo};

    assign vfb_rd_cmd_en = (rd_st == RD_ACTIVE) && read_burst_open &&
                           ddr_cmd_ready && (rd_cmd_cool == 2'd0);
    assign vfb_rd_addr   = {4'b0010, 4'b0000, buf_rd, rd_beat_idx, 3'b000};

    always @(posedge ddr_clk or negedge ddr_rst_n) begin
        if (!ddr_rst_n) begin
            cam_vs_sync         <= 3'b000;
            vid_vs_sync         <= 3'b000;
            cam_bad_sync        <= 2'b00;
            cam_vs_pending      <= 1'b0;
            vid_vs_pending      <= 1'b0;
            buf_wr              <= 2'd0;
            buf_ready           <= 2'd0;
            buf_rd              <= 2'd0;
            cam_frame_ever_done <= 1'b0;
            snapshot_valid_o    <= 1'b0;
            snapshot_bank_o     <= 2'd0;
            snapshot_seq_o      <= 8'd0;
            ready_seq           <= 8'd0;
            cam_frame_started   <= 1'b0;
            cam_drop_o          <= 1'b0;

            wr_st               <= WR_IDLE;
            wr_beat_idx         <= 16'd0;
            wr_burst_cnt        <= 5'd0;
            wr_pack_lo          <= 192'd0;
            wr_pack_hi          <= 64'd0;
            wr_wdog             <= 10'd0;
            wr_frame_bad        <= 1'b0;
            wr_complete_at_vsync <= 1'b0;
            vfb_wr_done         <= 1'b0;

            rd_st               <= RD_IDLE;
            rd_beat_idx         <= 16'd0;
            rd_cmd_cnt          <= 5'd0;
            rd_rsp_cnt          <= 5'd0;
            rd_cmd_cool         <= 2'd0;
            rd_wdog             <= 14'd0;
            rd_timed_out        <= 1'b0;
            rd_abort            <= 1'b0;
            vfb_rd_done         <= 1'b0;
            rd_vld_q            <= 1'b0;
            rd_dat_q            <= 256'd0;
            rd_buf_wr_ptr       <= 2'd0;
            rd_buf_rd_ptr       <= 2'd0;
            rd_buf_cnt          <= 3'd0;
            rd_unpack_sub       <= 2'd0;
            vid_fifo_wr_en      <= 1'b0;
            vid_fifo_wr_data    <= 64'd0;
        end else begin
            cam_vs_sync    <= {cam_vs_sync[1:0], cam_vsync};
            vid_vs_sync    <= {vid_vs_sync[1:0], vid_vsync};
            cam_bad_sync   <= {cam_bad_sync[0], cam_frame_bad || cam_overflow};
            vfb_wr_done    <= 1'b0;
            vfb_rd_done    <= 1'b0;
            vid_fifo_wr_en <= 1'b0;
            rd_vld_q       <= ddr_rd_valid;
            rd_dat_q       <= ddr_rd_data;

            // A request arriving during publication is served on the next
            // clock, after ready and writer bank indices have settled.
            if (snapshot_req_i) begin
                if (!snapshot_valid_o && cam_frame_ever_done && !cam_vs_pending) begin
                    snapshot_bank_o  <= buf_ready;
                    snapshot_seq_o   <= ready_seq;
                    snapshot_valid_o <= 1'b1;
                end
            end else begin
                snapshot_valid_o <= 1'b0;
            end

            if (cam_vs_ddr_rise) begin
                cam_vs_pending <= 1'b1;
                // The source FIFO is already being reset. Never finish a
                // candidate frame using data sampled during that reset.
                wr_complete_at_vsync <= (wr_beat_idx == FRAME_BEATS);
            end
            if (vid_vs_ddr_rise) vid_vs_pending <= 1'b1;

            // --- Handle Camera VSYNC cleanly when WR FSM is idle ---
            if (cam_vs_pending && (wr_st == WR_IDLE) && !vfb_wr_grant) begin
                cam_vs_pending <= 1'b0;
                cam_frame_started <= 1'b1;
                if (wr_complete_at_vsync && !wr_frame_bad && !cam_bad_sync[1]) begin
                    buf_ready           <= buf_wr;
                    ready_seq           <= ready_seq + 8'd1;
                    buf_wr              <= pick_free_buf(buf_wr, display_buffer,
                                             snapshot_valid_o ? snapshot_bank_o : buf_wr);
                    cam_frame_ever_done <= 1'b1;
                end else if (cam_frame_started) begin
                    cam_drop_o <= 1'b1;
                end
                wr_beat_idx <= 16'd0;
                wr_frame_bad <= 1'b0;
            end

            // --- Handle HDMI VSYNC cleanly when RD FSM is idle ---
            if (display_swap) begin
                vid_vs_pending <= 1'b0;
                buf_rd         <= buf_ready;
                rd_beat_idx    <= 16'd0;
                rd_buf_wr_ptr  <= 2'd0;
                rd_buf_rd_ptr  <= 2'd0;
                rd_buf_cnt     <= 3'd0;
                rd_unpack_sub  <= 2'd0;
            end

            // =================================================================
            // Camera Write Burst FSM (writes up to 4 x 256-bit beats per grant)
            // =================================================================
            if (cam_fifo_rd_en && cam_fifo_empty)
                wr_frame_bad <= 1'b1;

            case (wr_st)
                WR_IDLE: begin
                    wr_wdog <= 10'd0;
                    if (vfb_wr_grant && !vfb_wr_done) begin
                        wr_burst_cnt <= 5'd0;
                        if (!wr_has_beat || cam_vs_high || cam_vs_pending ||
                            wr_frame_bad || (wr_beat_idx >= FRAME_BEATS))
                            wr_st <= WR_END;
                        else
                            wr_st <= WR_LOAD0;
                    end
                end
                WR_LOAD0: begin
                    wr_st <= WR_LOAD1;
                end
                WR_LOAD1: begin
                    wr_pack_lo[63:0] <= cam_fifo_rd_data;
                    wr_st <= WR_LOAD2;
                end
                WR_LOAD2: begin
                    wr_pack_lo[127:64] <= cam_fifo_rd_data;
                    wr_st <= WR_LOAD3;
                end
                WR_LOAD3: begin
                    wr_pack_lo[191:128] <= cam_fifo_rd_data;
                    wr_st               <= WR_WAIT;
                    wr_wdog             <= 10'd0;
                end
                WR_WAIT: begin
                    // Capture 4th 64-bit word after WR_LOAD0..WR_LOAD3 (5-cycle UI cooldown)
                    wr_pack_hi <= cam_fifo_rd_data;
                    wr_wdog    <= 10'd0;
                    if (wr_abort_now)
                        wr_st <= WR_END;
                    else
                        wr_st <= WR_FIRE;
                end
                WR_FIRE: begin
                    if (wr_abort_now) begin
                        wr_st <= WR_END;
                    end else if (wr_fire_now) begin
                        wr_wdog      <= 10'd0;
                        wr_beat_idx  <= wr_beat_idx + 16'd1;
                        wr_burst_cnt <= wr_burst_cnt + 5'd1;
                        if ((wr_burst_cnt + 5'd1 >= BURST_BEATS) ||
                            (wr_beat_idx + 16'd1 >= FRAME_BEATS) ||
                            !wr_has_beat) begin
                            wr_st <= WR_END;
                        end else begin
                            wr_st <= WR_LOAD0;
                        end
                    end else if (wr_wdog == 10'd1023) begin
                        wr_frame_bad <= 1'b1;
                        wr_st        <= WR_END;
                    end else begin
                        wr_wdog <= wr_wdog + 10'd1;
                    end
                end
                WR_END: begin
                    vfb_wr_done <= 1'b1;
                    wr_st       <= WR_IDLE;
                end
                default: wr_st <= WR_IDLE;
            endcase

            // =================================================================
            // HDMI Read Burst FSM (issues 4 x 256-bit reads with 2-cycle UI
            // cooldown, waits for responses, and unpacks 16 x 64-bit words)
            // =================================================================
            case (rd_st)
                RD_IDLE: begin
                    rd_wdog      <= 14'd0;
                    rd_timed_out <= 1'b0;
                    rd_abort     <= 1'b0;
                    rd_cmd_cool  <= 2'd2;
                    if (vfb_rd_grant && !vfb_rd_done) begin
                        rd_cmd_cnt    <= 5'd0;
                        rd_rsp_cnt    <= 5'd0;
                        rd_buf_wr_ptr <= 2'd0;
                        rd_buf_rd_ptr <= 2'd0;
                        rd_buf_cnt    <= 3'd0;
                        rd_unpack_sub <= 2'd0;
                        if (rd_beat_idx >= FRAME_BEATS || hdmi_blank_reset)
                            rd_st <= RD_END;
                        else
                            rd_st <= RD_ACTIVE;
                    end
                end
                RD_ACTIVE: begin
                    // Tier 1 (1023 cyc): close new commands; wait for accepted reads.
                    // Tier 2 (8191 cyc): abort & release lane so arbiter never hangs.
                    if (vfb_rd_cmd_en || rd_vld_q) begin
                        rd_wdog <= 14'd0;
                    end else if (!rd_abort) begin
                        rd_wdog <= rd_wdog + 14'd1;
                        if (rd_wdog == 14'd1023)
                            rd_timed_out <= 1'b1;
                        if (rd_wdog == 14'd8191) begin
                            rd_timed_out <= 1'b1;
                            rd_abort     <= 1'b1;
                        end
                    end

                    // 1. Advance command counter + 2-cycle gw_cmd0 cmd_ready cooldown
                    if (vfb_rd_cmd_en) begin
                        rd_beat_idx <= rd_beat_idx + 16'd1;
                        rd_cmd_cnt  <= rd_cmd_cnt + 5'd1;
                        rd_cmd_cool <= 2'd2;
                    end else if (rd_cmd_cool != 2'd0) begin
                        rd_cmd_cool <= rd_cmd_cool - 2'd1;
                    end

                    // 2. Capture pipelined 256-bit DDR3 read beats into 4-entry unpack buffer
                    if (rd_vld_q && (rd_rsp_cnt != 5'h1F))
                        rd_rsp_cnt <= rd_rsp_cnt + 5'd1;
                    if (rd_push_buf) begin
                        rd_rsp_buf[rd_buf_wr_ptr] <= rd_dat_q;
                        rd_buf_wr_ptr             <= rd_buf_wr_ptr + 2'd1;
                    end

                    // 3. Unpack 256-bit buffer -> 4 x 64-bit pushes into HDMI Read FIFO
                    if (unpack_word) begin
                        vid_fifo_wr_en <= !hdmi_blank_reset && !vid_fifo_full;
                        case (rd_unpack_sub)
                            2'd0: vid_fifo_wr_data <= rd_rsp_buf[rd_buf_rd_ptr][63:0];
                            2'd1: vid_fifo_wr_data <= rd_rsp_buf[rd_buf_rd_ptr][127:64];
                            2'd2: vid_fifo_wr_data <= rd_rsp_buf[rd_buf_rd_ptr][191:128];
                            2'd3: vid_fifo_wr_data <= rd_rsp_buf[rd_buf_rd_ptr][255:192];
                        endcase
                        if (rd_unpack_sub == 2'd3) begin
                            rd_unpack_sub <= 2'd0;
                            rd_buf_rd_ptr <= rd_buf_rd_ptr + 2'd1;
                        end else begin
                            rd_unpack_sub <= rd_unpack_sub + 2'd1;
                        end
                    end

                    // Track occupancy of 4-entry 256-bit unpack buffer
                    case ({rd_push_buf, unpack_word && (rd_unpack_sub == 2'd3)})
                        2'b10:   rd_buf_cnt <= rd_buf_cnt + 3'd1;
                        2'b01:   rd_buf_cnt <= rd_buf_cnt - 3'd1;
                        default: rd_buf_cnt <= rd_buf_cnt;
                    endcase

                    // Timeout stops submitting commands. Drain accepted responses
                    // (or release on Tier-2 abort / >= extra response) without deadlock.
                    if (!read_burst_open && ((rd_rsp_cnt >= rd_cmd_cnt) || rd_abort) &&
                        (rd_buf_cnt == 3'd0) && !ddr_rd_valid && !rd_vld_q) begin
                        rd_st <= RD_END;
                    end
                end
                RD_END: begin
                    vfb_rd_done <= 1'b1;
                    rd_st       <= RD_IDLE;
                end
                default: rd_st <= RD_IDLE;
            endcase
        end
    end
endmodule
