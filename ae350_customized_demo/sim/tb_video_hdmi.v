// =============================================================================
// Testbench: tb_video_hdmi
// Function : Comprehensive Self-Checking RTL Verification:
//            1. OV5640 DVP -> Async CDC FIFO -> 40-BSRAM 320x240 AI FB
//            2. lpr_ddr_vfb 256-bit Triple-Buffered DDR3 VFB (with realistic
//               read latency + independent cmd_ready/wr_data_rdy backpressure +
//               concurrent write/read + frame pointer swap)
//            3. lpr_sharpen_3x3 2-line SDPB unsharp mask (flat, edge boost,
//               overflow/underflow clamp, column alignment, bypass mode)
//            4. lpr_hdmi_osd Full 1280x720@60Hz HD + Sharpen + OSD Compositor
// =============================================================================
`timescale 1ns/1ps

module tb_video_hdmi;
    reg clk_50m = 1'b0;
    reg hclk    = 1'b0;
    reg vclk    = 1'b0;
    reg pclk    = 1'b0;
    reg ddr_clk = 1'b0;
    reg rst_n   = 1'b0;

    always #10.0  clk_50m = ~clk_50m; // 50 MHz
    always #10.0  hclk    = ~hclk;    // 50 MHz
    always #6.75  vclk    = ~vclk;    // 74.07 MHz
    always #6.0   pclk    = ~pclk;    // 83.33 MHz
    always #5.0   ddr_clk = ~ddr_clk; // 100.0 MHz (DDR3 user clock)

    // =========================================================================
    // DUT 1: OV5640 Capture + 40-BSRAM 320x240 AI FB + 1280x720 HDMI OSD
    // =========================================================================
    reg        cmos_vsync = 1'b0;
    reg        cmos_href  = 1'b0;
    reg  [7:0] cmos_db    = 8'd0;
    wire       cmos_scl, cmos_sda;
    pullup(cmos_scl);
    pullup(cmos_sda);

    reg         fb_busy = 1'b0;
    wire        cam_fb_we;
    wire [16:0] cam_fb_addr;
    wire [7:0]  cam_fb_data;
    wire        i2c_done, i2c_err, cam_active;
    wire [7:0]  frame_cnt;
    wire        cam_hd_rst_n, cam_hd_vsync, cam_hd_pix_vld;
    wire [15:0] cam_hd_pix_data;

    lpr_cam_capture u_cap (
        .clk_50m       (clk_50m),
        .rst_n         (rst_n),
        .hclk          (hclk),
        .hresetn       (rst_n),
        .fb_busy_i     (fb_busy),
        .fb_we_o       (cam_fb_we),
        .fb_addr_o     (cam_fb_addr),
        .fb_data_o     (cam_fb_data),
        .i2c_done_o    (i2c_done),
        .i2c_err_o     (i2c_err),
        .cam_active_o  (cam_active),
        .frame_cnt_o   (frame_cnt),
        .hd_rst_n_o    (cam_hd_rst_n),
        .hd_vsync_o    (cam_hd_vsync),
        .hd_frame_bad_o(),
        .hd_pix_vld_o  (cam_hd_pix_vld),
        .hd_pix_data_o (cam_hd_pix_data),
        .cmos_scl      (cmos_scl),
        .cmos_sda      (cmos_sda),
        .cmos_vsync    (cmos_vsync),
        .cmos_href     (cmos_href),
        .cmos_pclk     (pclk),
        .cmos_db       (cmos_db),
        .cmos_rst_n    (),
        .cmos_pwdn     ()
    );

    reg         cpu_rd_en   = 1'b0;
    reg  [16:0] cpu_rd_addr = 17'd0;
    wire [7:0]  fb_porta_rd;
    wire [16:0] hdmi_fb_addr;
    wire [7:0]  hdmi_fb_data;

    lpr_video_fb u_fb (
        .clk_a  (hclk),
        .we_a   (cpu_rd_en ? 1'b0 : cam_fb_we),
        .addr_a (cpu_rd_en ? cpu_rd_addr : cam_fb_addr),
        .wd_a   (cam_fb_data),
        .rd_a   (fb_porta_rd),
        .clk_b  (vclk),
        .addr_b (hdmi_fb_addr),
        .rd_b   (hdmi_fb_data)
    );

    // Feed live synthetic 16-bit HD pixel pattern into u_osd when hd_rd_en_o pulses
    wire        osd_hd_vs;
    wire        osd_hd_rd_en;
    reg  [15:0] osd_hd_pix = 16'd0;
    reg         osd_hd_ready = 1'b1;
    integer osd_src_x = 0, osd_src_y = 0;
    function test_marker;
        input integer x, y;
        begin
            test_marker = ((x == 0 || x == 1279) && (y == 0 || y == 719)) ||
                          (x == 1000 && y == 500);
        end
    endfunction

    always @(posedge vclk) begin
        if (osd_hd_vs) begin
            osd_src_x <= 0;
            osd_src_y <= 0;
        end else if (osd_hd_rd_en) begin
            osd_hd_pix <= test_marker(osd_src_x, osd_src_y) ? 16'hFFFF : 16'h4A69;
            if (osd_src_x == 1279) begin
                osd_src_x <= 0;
                osd_src_y <= osd_src_y + 1;
            end else begin
                osd_src_x <= osd_src_x + 1;
            end
        end
    end

    wire       rgb_vs, rgb_hs, rgb_de;
    wire [7:0] rgb_r, rgb_g, rgb_b;

    wire [95:0] txt0 = {
        8'h20, 8'h20, 8'h20, 8'h20,
        "3", "5", "3", "5",
        "8", "A", "9", "5"
    };

    reg [1:0] osd_sharp_profile = 2'd2;
    lpr_hdmi_osd u_osd (
        .video_clk      (vclk),
        .rst_n          (rst_n),
        .fb_rd_addr_o   (hdmi_fb_addr),
        .fb_rd_data_i   (hdmi_fb_data),
        .hd_vs_o        (osd_hd_vs),
        .hd_rd_en_o     (osd_hd_rd_en),
        .hd_pix_data_i  (osd_hd_pix),
        .hd_ready_i     (osd_hd_ready),
        .sharp_profile_i(osd_sharp_profile),
        .osd_en_i       (1'b1),
        .tpg_en_i       (1'b0),
        .cam_active_i   (cam_active),
        .hil_fb_mode_i  (1'b0),
        .osd_n_box_i    (3'd1),
        .box_x0_flat_i  ({27'd0, 9'd64}),
        .box_y0_flat_i  ({24'd0, 8'd81}),
        .box_x1_flat_i  ({27'd0, 9'd204}),
        .box_y1_flat_i  ({24'd0, 8'd151}),
        .box_len_flat_i ({12'd0, 4'd8}),
        .box_txt_flat_i ({288'd0, txt0}),
        .rgb_vs_o       (rgb_vs),
        .rgb_hs_o       (rgb_hs),
        .rgb_de_o       (rgb_de),
        .rgb_r_o        (rgb_r),
        .rgb_g_o        (rgb_g),
        .rgb_b_o        (rgb_b)
    );

    // =========================================================================
    // DUT 2: lpr_ddr_vfb + Realistic 256-bit DDR3 + Arbiter Behavioral Model
    //        Tests 64-beat (1024-pixel) frames with random cmd_ready/wr_data_rdy
    //        backpressure and 6-cycle DDR3 read latency!
    // =========================================================================
    localparam [15:0] SIM_BEATS = 16'd64; // 64 x 16 = 1024 pixels per frame

    reg         vfb_cam_vs   = 1'b0;
    reg         vfb_cam_vld  = 1'b0;
    reg  [15:0] vfb_cam_pix  = 16'd0;
    reg         vfb_vid_vs   = 1'b0;
    reg         vfb_vid_de   = 1'b0;
    wire [15:0] vfb_vid_pix;
    wire        vfb_hd_ready;
    wire        vfb_cam_drop, vfb_vid_underflow;
    reg         snapshot_request = 1'b0;
    wire        snapshot_valid;
    wire [1:0]  snapshot_bank;
    wire [7:0]  snapshot_seq;
    reg  [1:0]  pinned_bank;
    integer     capture_id, pinned_word, pixel_lane;
    reg         vfb_cam_bad = 1'b0;
    reg         stall_ddr = 1'b0;
    reg         stall_response = 1'b0;

    wire        vfb_rd_req, vfb_rd_done, vfb_rd_cmd_en;
    wire [28:0] vfb_rd_addr;
    wire        vfb_wr_req, vfb_wr_done, vfb_wr_cmd_en, vfb_wr_dat_en;
    wire [28:0] vfb_wr_addr;
    wire [255:0] vfb_wr_data;

    reg  [1:0]  arb_state = 2'd0; // 0=IDLE, 1=RD, 2=WR
    wire        vfb_rd_grant = (arb_state == 2'd1);
    wire        vfb_wr_grant = (arb_state == 2'd2);

    // Pseudo-random independent backpressure on cmd_ready and wr_data_rdy!
    reg  [15:0] lfsr = 16'hACE1;
    wire        sim_cmd_ready   = !stall_ddr && !stall_response && (lfsr[2:0] != 3'b000);
    wire        sim_wr_data_rdy = !stall_ddr && (lfsr[5:3] != 3'b000); // independent ~87.5% ready

    // Behavioral 3-buffer x 256-beat DDR3 storage
    reg [255:0] ddr_mem [0:3][0:255];

    // Independent DDR3 write command & write data FIFOs (verifies exact 1:1 parity!)
    reg [28:0]  wcmd_q [0:63];
    reg [5:0]   wcmd_wp = 0, wcmd_rp = 0;
    reg [255:0] wdat_q [0:63];
    reg [5:0]   wdat_wp = 0, wdat_rp = 0;

    // 6-stage DDR3 read latency pipeline
    reg         rd_pipe_vld [0:5];
    reg [255:0] rd_pipe_dat [0:5];
    wire        sim_rd_valid = rd_pipe_vld[5] && !stall_response;
    wire [255:0] sim_rd_data = rd_pipe_dat[5];

    integer pi;
    reg [1:0]  w_buf;
    reg [15:0] w_beat;
    always @(posedge ddr_clk or negedge rst_n) begin
        if (!rst_n) begin
            arb_state <= 2'd0;
            lfsr      <= 16'hACE1;
            wcmd_wp   <= 0; wcmd_rp <= 0;
            wdat_wp   <= 0; wdat_rp <= 0;
            for (pi = 0; pi < 6; pi = pi + 1) begin
                rd_pipe_vld[pi] <= 1'b0;
                rd_pipe_dat[pi] <= 256'd0;
            end
        end else begin
            lfsr <= {lfsr[14:0], lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]};

            // Exact mirror of gw_ahb_ddr3 arbiter
            case (arb_state)
                2'd0: begin
                    if (vfb_rd_req)      arb_state <= 2'd1;
                    else if (vfb_wr_req) arb_state <= 2'd2;
                end
                2'd1: if (vfb_rd_done) arb_state <= 2'd0;
                2'd2: if (vfb_wr_done) arb_state <= 2'd0;
                default: arb_state <= 2'd0;
            endcase

            // Capture write commands & write data into separate queues
            if (vfb_wr_grant && vfb_wr_cmd_en && sim_cmd_ready) begin
                wcmd_q[wcmd_wp] <= vfb_wr_addr;
                wcmd_wp         <= wcmd_wp + 6'd1;
            end
            if (vfb_wr_grant && vfb_wr_dat_en && sim_wr_data_rdy) begin
                wdat_q[wdat_wp] <= vfb_wr_data;
                wdat_wp         <= wdat_wp + 6'd1;
            end
            // Commit paired (addr, data) to DDR3 memory array
            if ((wcmd_wp != wcmd_rp) && (wdat_wp != wdat_rp)) begin
                w_buf  = wcmd_q[wcmd_rp][20:19];
                w_beat = wcmd_q[wcmd_rp][18:3];
                ddr_mem[w_buf][w_beat[7:0]] <= wdat_q[wdat_rp];
                wcmd_rp <= wcmd_rp + 6'd1;
                wdat_rp <= wdat_rp + 6'd1;
            end

            // 6-cycle read latency pipe with optional delayed response.
            if (!stall_response) begin
                for (pi = 5; pi > 0; pi = pi - 1) begin
                    rd_pipe_vld[pi] <= rd_pipe_vld[pi-1];
                    rd_pipe_dat[pi] <= rd_pipe_dat[pi-1];
                end
                if (vfb_rd_grant && vfb_rd_cmd_en && sim_cmd_ready) begin
                    rd_pipe_vld[0] <= 1'b1;
                    rd_pipe_dat[0] <= ddr_mem[vfb_rd_addr[20:19]][vfb_rd_addr[10:3]];
                end else begin
                    rd_pipe_vld[0] <= 1'b0;
                    rd_pipe_dat[0] <= 256'd0;
                end
            end
        end
    end

    lpr_ddr_vfb #(
        .FRAME_BEATS     (SIM_BEATS)
    ) u_vfb (
        .cam_clk         (pclk),
        .cam_rst_n       (rst_n),
        .cam_vsync       (vfb_cam_vs),
        .cam_frame_bad   (vfb_cam_bad),
        .cam_pix_vld     (vfb_cam_vld),
        .cam_pix_data    (vfb_cam_pix),
        .vid_clk         (vclk),
        .vid_rst_n       (rst_n),
        .vid_vsync       (vfb_vid_vs),
        .vid_de          (vfb_vid_de),
        .vid_pix_data    (vfb_vid_pix),
        .hd_ready_o      (vfb_hd_ready),
        .snapshot_req_i  (snapshot_request),
        .snapshot_valid_o(snapshot_valid),
        .snapshot_bank_o (snapshot_bank),
        .snapshot_seq_o  (snapshot_seq),
        .cam_drop_o      (vfb_cam_drop),
        .vid_underflow_o (vfb_vid_underflow),
        .ddr_clk         (ddr_clk),
        .ddr_rst_n       (rst_n),
        .vfb_rd_req      (vfb_rd_req),
        .vfb_rd_grant    (vfb_rd_grant),
        .vfb_rd_done     (vfb_rd_done),
        .vfb_rd_cmd_en   (vfb_rd_cmd_en),
        .vfb_rd_addr     (vfb_rd_addr),
        .ddr_cmd_ready   (sim_cmd_ready),
        .ddr_rd_valid    (sim_rd_valid),
        .ddr_rd_data     (sim_rd_data),
        .vfb_wr_req      (vfb_wr_req),
        .vfb_wr_grant    (vfb_wr_grant),
        .vfb_wr_done     (vfb_wr_done),
        .vfb_wr_cmd_en   (vfb_wr_cmd_en),
        .vfb_wr_dat_en   (vfb_wr_dat_en),
        .vfb_wr_addr     (vfb_wr_addr),
        .vfb_wr_data     (vfb_wr_data),
        .ddr_wr_data_rdy (sim_wr_data_rdy)
    );

    // =========================================================================
    // DUT 3: lpr_sharpen_3x3 Standalone Bit-Exact Kernel Verification
    // =========================================================================
    reg         shp_en  = 1'b1;
    reg         shp_soft = 1'b0;
    reg         shp_de  = 1'b0;
    reg  [10:0] shp_vx  = 11'd0;
    reg  [9:0]  shp_vy  = 10'd0;
    reg  [15:0] shp_pix = 16'd0;
    wire [7:0]  shp_r8, shp_g8, shp_b8;

    lpr_sharpen_3x3 u_shp_tb (
        .clk   (vclk),
        .rst_n (rst_n),
        .en_i  (shp_en),
        .soft_i(shp_soft),
        .de_i  (shp_de),
        .vx_i  (shp_vx),
        .vy_i  (shp_vy),
        .pix_i (shp_pix),
        .r8_o  (shp_r8),
        .g8_o  (shp_g8),
        .b8_o  (shp_b8)
    );

    // Helper: deterministic unique RGB565 pixel per (frame_id, idx)
    function [15:0] gen_pix;
        input [3:0]  fid;
        input [11:0] idx;
        begin
            gen_pix = {fid, idx};
        end
    endfunction

    // Helper task: drive 1 complete 1024-pixel HD camera frame into u_vfb
    task send_vfb_cam_frame;
        input [3:0] fid;
        input integer pixels;
        input bad_geometry;
        integer i;
        begin
            @(posedge pclk); vfb_cam_vs <= 1'b1; vfb_cam_vld <= 1'b0;
            repeat (16) @(posedge pclk);
            @(posedge pclk); vfb_cam_vs <= 1'b0;
            repeat (16) @(posedge pclk);
            for (i = 0; i < pixels; i = i + 1) begin
                @(posedge pclk);
                vfb_cam_vld <= 1'b1;
                vfb_cam_pix <= gen_pix(fid, i[11:0]);
                // Simulate 2-PCLK-per-pixel OV5640 DVP cadence
                @(posedge pclk);
                vfb_cam_vld <= 1'b0;
            end
            repeat (120) @(posedge pclk); // V_FP blanking so tail bursts drain into DDR3
            // Pulse VSYNC to promote completed frame!
            @(posedge pclk);
            vfb_cam_bad <= bad_geometry;
            vfb_cam_vs <= 1'b1;
            repeat (16) @(posedge pclk);
            @(posedge pclk); vfb_cam_vs <= 1'b0;
            repeat (20) @(posedge pclk);
        end
    endtask

    // Helper task: scan 1 complete 1024-pixel HDMI frame from u_vfb and check bit-exact!
    task check_vfb_hdmi_frame;
        input [3:0] expected_fid;
        input integer compare_from;
        output integer frame_errs;
        integer i, line, col;
        reg [15:0] exp_px;
        begin
            frame_errs = 0;
            // HDMI VSYNC pulse (resets read FIFO & switches buf_rd <= buf_ready)
            @(posedge vclk); vfb_vid_vs <= 1'b1; vfb_vid_de <= 1'b0;
            repeat (20) @(posedge vclk);
            @(posedge vclk); vfb_vid_vs <= 1'b0;
            // Back porch: let DDR3 pre-fill HDMI read FIFO (64 words = 256 px takes <80 ddr_clk)
            repeat (200) @(posedge vclk);

            // Scan 8 lines x 128 pixels with horizontal blanking between lines!
            // Drive vid_de on negedge (stable before posedge) and verify 1-cycle vid_pix_data after posedge!
            i = 0;
            for (line = 0; line < 8; line = line + 1) begin
                for (col = 0; col < 128; col = col + 1) begin
                    @(negedge vclk);
                    vfb_vid_de = 1'b1;
                    @(posedge vclk);
                    #1;
                    exp_px = gen_pix(expected_fid, i[11:0]);
                    if (i >= compare_from && vfb_vid_pix !== exp_px) begin
                        if (frame_errs < 8)
                            $display("[FAIL] VFB F%0d px=%0d (y=%0d,x=%0d): got 0x%04x exp 0x%04x",
                                     expected_fid, i, line, col, vfb_vid_pix, exp_px);
                        frame_errs = frame_errs + 1;
                    end
                    i = i + 1;
                end
                @(negedge vclk);
                vfb_vid_de = 1'b0;
                repeat (16) @(posedge vclk); // H_BLANK
            end
        end
    endtask

    integer x, y, errs, vfb_errs, shp_errs;
    integer de_cnt, green_box_cnt, yellow_txt_cnt, hud_txt_cnt, hd_teal_cnt;
    reg [7:0] expected_rgb332;
    reg [7:0] img_r [0:5][0:15];
    reg [7:0] got_r [0:5][0:15];
    integer sharp_mode;
    reg [23:0] left_edge [0:2], right_edge [0:2];

    initial begin
        errs     = 0;
        vfb_errs = 0;
        shp_errs = 0;
        #100 rst_n = 1'b1;
        #200;

        // =====================================================================
        // TEST 1: OV5640 -> Async CDC FIFO -> 40-BSRAM 320x240 AI FB
        // =====================================================================
        @(posedge pclk); cmos_vsync <= 1'b1;
        repeat (4) @(posedge pclk);
        cmos_vsync <= 1'b0;
        repeat (4) @(posedge pclk);

        for (y = 0; y < 6; y = y + 1) begin
            for (x = 0; x < 16; x = x + 1) begin
                @(posedge pclk);
                cmos_href <= 1'b1;
                cmos_db   <= {y[1:0], 3'b101, x[2:0]};
                @(posedge pclk);
                cmos_db   <= 8'h58;
            end
            @(posedge pclk);
            cmos_href <= 1'b0;
            repeat (6) @(posedge pclk);
        end
        repeat (100) @(posedge hclk);

        if (!cam_active || frame_cnt != 8'd1) begin
            $display("[FAIL] cam_active=%0d frame_cnt=%0d (expected 1, 1)", cam_active, frame_cnt);
            errs = errs + 1;
        end else begin
            $display("[PASS] TEST 1a: OV5640 VSYNC detected: cam_active=%0d frame_cnt=%0d", cam_active, frame_cnt);
        end

        fb_busy   <= 1'b1;
        cpu_rd_en <= 1'b1;
        for (y = 0; y < 2; y = y + 1) begin
            for (x = 0; x < 4; x = x + 1) begin
                expected_rgb332 = { (y == 0) ? 3'b001 : 3'b111, (x[0] ? 3'b100 : 3'b000), 2'b11 };
                cpu_rd_addr <= y * 320 + x;
                @(posedge hclk);
                @(posedge hclk);
                #1;
                if (fb_porta_rd !== expected_rgb332) begin
                    $display("[FAIL] FB(%0d,%0d): got 0x%02x expected 0x%02x", x, y, fb_porta_rd, expected_rgb332);
                    errs = errs + 1;
                end
            end
        end
        cpu_rd_en <= 1'b0;
        fb_busy   <= 1'b0;
        if (errs == 0) $display("[PASS] TEST 1b: 40-BSRAM 320x240 AI FB 4x3 decimator 100%% bit-exact!");

        // =====================================================================
        // TEST 2: lpr_ddr_vfb 256-bit Triple-Buffered DDR3 VFB (2 Full Frames)
        // =====================================================================
        snapshot_request = 1'b1;
        send_vfb_cam_frame(4'h3, 1008, 1'b0);
        if (snapshot_valid || vfb_hd_ready || !vfb_cam_drop)
            $fatal(1, "Truncated first frame was published or its error was lost");
        send_vfb_cam_frame(4'hA, 1024, 1'b0);
        repeat (40) @(posedge ddr_clk);
        if (!snapshot_valid || snapshot_seq != 8'd1)
            $fatal(1, "Snapshot request failed on the first complete camera frame");
        pinned_bank = snapshot_bank;
        if (!vfb_hd_ready) begin
            $display("[FAIL] TEST 2: hd_ready_o did not assert after Frame 0!");
            errs = errs + 1;
        end
        check_vfb_hdmi_frame(4'hA, 0, vfb_errs);
        if (vfb_errs != 0) begin
            $display("[FAIL] TEST 2a: VFB Frame 0 had %0d mismatches!", vfb_errs);
            errs = errs + vfb_errs;
        end else begin
            $display("[PASS] TEST 2a: DDR3 Triple-Buffer VFB Frame 0 (1024/1024 RGB565 px) 100%% bit-exact!");
        end

        // Write Frame 1 into next free buffer while checking 1:1 DDR3 cmd/data parity
        send_vfb_cam_frame(4'h4, 1024, 1'b1);
        check_vfb_hdmi_frame(4'hA, 0, vfb_errs);
        if (vfb_errs)
            $fatal(1, "Bad DVP geometry displaced the last complete frame");
        for (capture_id = 0; capture_id < 5; capture_id = capture_id + 1) begin
            send_vfb_cam_frame(capture_id[3:0], 1024, 1'b0);
            check_vfb_hdmi_frame(capture_id[3:0], 0, vfb_errs);
            if (vfb_errs || !snapshot_valid || snapshot_bank != pinned_bank || snapshot_seq != 8'd1)
                $fatal(1, "Live scan stopped or the pinned bank changed during inference");
            for (pinned_word = 0; pinned_word < SIM_BEATS; pinned_word = pinned_word + 1)
                for (pixel_lane = 0; pixel_lane < 16; pixel_lane = pixel_lane + 1)
                    if (ddr_mem[pinned_bank][pinned_word][16*pixel_lane +: 16] !==
                        gen_pix(4'hA, pinned_word * 16 + pixel_lane))
                        $fatal(1, "Capture overwrote an OCR snapshot pixel");
        end
        @(negedge ddr_clk); snapshot_request = 1'b0;
        repeat (4) @(negedge ddr_clk);
        if (snapshot_valid) $fatal(1, "Snapshot release failed");
        snapshot_request = 1'b1;
        repeat (4) @(negedge ddr_clk);
        if (!snapshot_valid || snapshot_seq != 8'd6 ||
            ddr_mem[snapshot_bank][0][15:0] !== gen_pix(4'h4, 0))
            $fatal(1, "Reacquire did not pin the latest complete frame");
        snapshot_request = 1'b0;
        $display("[PASS] pinned HD frame survives five frame swaps while HDMI stays live");
        send_vfb_cam_frame(4'h5, 1024, 1'b0);
        repeat (40) @(posedge ddr_clk);
        if ((wcmd_wp != wcmd_rp) || (wdat_wp != wdat_rp)) begin
            $display("[FAIL] TEST 2b: DDR3 write cmd/data FIFO imbalance (wcmd=%0d/%0d wdat=%0d/%0d)!",
                     wcmd_wp, wcmd_rp, wdat_wp, wdat_rp);
            errs = errs + 1;
        end
        check_vfb_hdmi_frame(4'h5, 0, vfb_errs);
        if (vfb_errs != 0) begin
            $display("[FAIL] TEST 2b: VFB Frame 1 had %0d mismatches!", vfb_errs);
            errs = errs + vfb_errs;
        end else begin
            $display("[PASS] TEST 2b: DDR3 Triple-Buffer VFB Frame 1 swap + backpressure (1024/1024 px) 100%% bit-exact!");
        end

        // =====================================================================
        if (vfb_vid_underflow)
            $fatal(1, "Unexpected underflow before the injected DDR stall");
        stall_ddr = 1'b1;
        fork
            check_vfb_hdmi_frame(4'h5, 512, vfb_errs);
            begin
                @(posedge vfb_vid_de);
                repeat (60) @(negedge vclk);
                stall_ddr = 1'b0;
            end
        join
        if (vfb_errs || !vfb_vid_underflow)
            $fatal(1, "HDMI missed the underflow or failed to resume at the right pixel");
        $display("[PASS] TEST 2c: rejected bad frames and re-aligned HDMI after a DDR stall");

        // Keep an accepted DDR read outstanding longer than the burst timeout.
        // The arbiter must retain the read grant until that response drains,
        // even when HDMI has already reached the next VSYNC.
        @(negedge vclk);
        vfb_vid_vs = 1'b1;
        repeat (20) @(negedge vclk);
        vfb_vid_vs = 1'b0;
        @(posedge ddr_clk);
        while (!(vfb_rd_grant && vfb_rd_cmd_en && sim_cmd_ready))
            @(posedge ddr_clk);
        @(negedge ddr_clk);
        stall_response = 1'b1;
        vfb_vid_vs = 1'b1;
        repeat (1050) @(negedge ddr_clk);
        if (!vfb_rd_grant || vfb_rd_done)
            $fatal(1, "Read lane released before its accepted command drained");
        stall_response = 1'b0;
        repeat (100) @(negedge ddr_clk);
        vfb_vid_vs = 1'b0;
        check_vfb_hdmi_frame(4'h5, 0, vfb_errs);
        if (vfb_errs)
            $fatal(1, "Late DDR response corrupted the next scan");
        $display("[PASS] TEST 2d: delayed response drained before reopening the HDMI read lane");

        // TEST 3: lpr_sharpen_3x3 (Flat + Edge Boost + Spike Clamp + Alignment)
        // =====================================================================
        // Build 6x16 R5 test image:
        //   Left half (x < 8): R5 = 8; Right half (x >= 8): R5 = 20 (vertical step edge!)
        //   Impulse spike at (y=3, x=4): R5 = 31 surrounded by 8 (tests max clamp!)
        for (y = 0; y < 6; y = y + 1) begin
            for (x = 0; x < 16; x = x + 1) begin
                img_r[y][x] = (x < 8) ? 8'd8 : 8'd20;
            end
        end
        img_r[3][4] = 8'd31;

        for (sharp_mode = 0; sharp_mode <= 2; sharp_mode = sharp_mode + 1) begin
            shp_en = (sharp_mode != 0);
            shp_soft = (sharp_mode == 1);
            for (y = 0; y < 6; y = y + 1) begin
                for (x = 0; x < 16; x = x + 1) begin
                    @(negedge vclk);
                    shp_de  = 1'b1;
                    shp_vx  = x[10:0];
                    shp_vy  = y[9:0];
                    shp_pix = {img_r[y][x][4:0], img_r[y][x][4:0], 1'b0, img_r[y][x][4:0]};
                    @(posedge vclk);
                    #1;
                    // 2-cycle pipeline: output for input (x-1, y) is ready right after posedge x!
                    if (x >= 1) got_r[y][x - 1] = shp_r8;
                    if (y == 3 && x == 9) left_edge[sharp_mode] = {shp_r8, shp_g8, shp_b8};
                    if (y == 3 && x == 10) right_edge[sharp_mode] = {shp_r8, shp_g8, shp_b8};
                end
                @(negedge vclk);
                shp_de = 1'b0;
                @(posedge vclk);
                #1;
                got_r[y][15] = shp_r8;
                repeat (4) @(posedge vclk);
            end
        end

        // Native and soft modes share the same center and RGB latency as standard.
        if (left_edge[0] !== {8'd66,8'd65,8'd66} || right_edge[0] !== {8'd165,8'd162,8'd165})
            $fatal(1, "Native profile changed an RGB565 edge");
        if (left_edge[1] !== {8'd49,8'd52,8'd49} || right_edge[1] !== {8'd173,8'd174,8'd173})
            $fatal(1, "Soft profile did not apply the signed 1/8 boost to all channels");
        if (left_edge[2] !== {8'd41,8'd40,8'd41} || right_edge[2] !== {8'd189,8'd186,8'd189})
            $fatal(1, "Standard profile did not apply the signed 1/4 boost to all channels");

        // Check expected outputs at output coordinates (out at vx_d1=x, vy_d1=y centers on (x-1, y-1)):
        // 1. Flat dark region center=(2,2) -> arrives at (y=3, x=3): C=8, all neighbors=8 -> lap=0 -> out_r5=8 -> r8=8'b01000_010=66
        if (got_r[3][3] !== 8'd66) begin
            $display("[FAIL] SHP flat dark (3,3): got %0d exp 66", got_r[3][3]);
            shp_errs = shp_errs + 1;
        end
        // 2. Flat bright region center=(12,2) -> arrives at (y=3, x=13): C=20, all=20 -> lap=0 -> out_r5=20 -> r8=8'b10100_101=165
        if (got_r[3][13] !== 8'd165) begin
            $display("[FAIL] SHP flat bright (3,13): got %0d exp 165", got_r[3][13]);
            shp_errs = shp_errs + 1;
        end
        // 3. Vertical step dark side center=(7,2) -> arrives at (y=3, x=8): C=8, U=8, D=8, L=8, R=20 -> lap=-12 -> -12>>>2=-3 -> out_r5=5 -> r8=8'b00101_001=41
        if (got_r[3][8] !== 8'd41) begin
            $display("[FAIL] SHP edge dark (3,8): got %0d exp 41", got_r[3][8]);
            shp_errs = shp_errs + 1;
        end
        // 4. Vertical step bright side center=(8,2) -> arrives at (y=3, x=9): C=20, U=20, D=20, L=8, R=20 -> lap=+12 -> +3 -> out_r5=23 -> r8=8'b10111_101=189
        if (got_r[3][9] !== 8'd189) begin
            $display("[FAIL] SHP edge bright (3,9): got %0d exp 189", got_r[3][9]);
            shp_errs = shp_errs + 1;
        end
        // 5. Peak spike center=(4,3) -> arrives at (y=4, x=5): C=31, U=D=L=R=8 -> lap=92 -> 31+23=54 -> clamp 31 -> r8=255!
        if (got_r[4][5] !== 8'd255) begin
            $display("[FAIL] SHP spike clamp (4,5): got %0d exp 255", got_r[4][5]);
            shp_errs = shp_errs + 1;
        end
        // 6. Column-alignment check: row_m2 pixel directly ABOVE spike (center=(4,4), U=31, C=D=L=R=8) -> arrives at (y=5, x=5): lap=-23 -> -23>>>2=-6 -> 8-6=2 -> r8=8'b00010_000=16!
        if (got_r[5][5] !== 8'd16) begin
            $display("[FAIL] SHP row_m2 vertical align (5,5): got %0d exp 16", got_r[5][5]);
            shp_errs = shp_errs + 1;
        end

        if (shp_errs != 0) begin
            $display("[FAIL] TEST 3: lpr_sharpen_3x3 had %0d errors!", shp_errs);
            errs = errs + shp_errs;
        end else begin
            $display("[PASS] TEST 3: lpr_sharpen_3x3 2-line SDPB kernel (flat/edge/clamp/row_m2 align) 100%% bit-exact!");
        end

        // =====================================================================
        // TEST 4: Full 1280x720@60Hz HDMI Frame + HD Video + Sharpen + OSD
        // =====================================================================
        @(posedge rgb_vs);
        @(negedge rgb_vs);
        de_cnt         = 0;
        green_box_cnt  = 0;
        yellow_txt_cnt = 0;
        hud_txt_cnt    = 0;
        hd_teal_cnt    = 0;
        while (!rgb_vs) begin
            @(posedge vclk);
            if (rgb_de) begin
                de_cnt = de_cnt + 1;
                if (de_cnt == 1000)
                    osd_sharp_profile <= 2'd0;
                if (u_osd.s_sharp_profile !== 2'd2)
                    $fatal(1, "Sharp profile changed in the middle of a scan");
                if (rgb_r == 8'd0 && rgb_g == 8'd255 && rgb_b == 8'd64)
                    green_box_cnt = green_box_cnt + 1;
                if (rgb_r == 8'd255 && rgb_g == 8'd245 && rgb_b == 8'd40)
                    yellow_txt_cnt = yellow_txt_cnt + 1;
                if (rgb_r == 8'd240 && rgb_g == 8'd255 && rgb_b == 8'd80)
                    hud_txt_cnt = hud_txt_cnt + 1;
                // Flat HD teal 0x4A69 -> R5=9 (74), G6=19 (77), B5=9 (74)
                if (rgb_r == 8'd74 && rgb_g == 8'd77 && rgb_b == 8'd74)
                    hd_teal_cnt = hd_teal_cnt + 1;
                x = (de_cnt - 1) % 1280;
                y = (de_cnt - 1) / 1280;
                if (test_marker(x, y) && {rgb_r, rgb_g, rgb_b} !== ((y == 0) ? 24'h3F4B57 : 24'hFFFFFF))
                    $fatal(1, "Sharpen/HD raster offset at (%0d,%0d): %h", x, y, {rgb_r, rgb_g, rgb_b});
                if (!test_marker(x, y) && {rgb_r, rgb_g, rgb_b} === 24'hFFFFFF)
                    $fatal(1, "Unexpected displaced sharp pixel at (%0d,%0d)", x, y);
            end
        end

        @(negedge osd_hd_vs);
        @(posedge vclk);
        #1;
        if (u_osd.s_sharp_profile !== 2'd0)
            $fatal(1, "Pending sharp profile was not latched in vertical blanking");
        $display("[PASS] Native, 1/8 and 1/4 profiles; video mode changes on vertical sync");
        $display("[INFO] HDMI 720p HD Frame: active_px=%0d (exp 921600), hd_px=%0d, box_px=%0d, plate_txt=%0d, hud_txt=%0d",
                 de_cnt, hd_teal_cnt, green_box_cnt, yellow_txt_cnt, hud_txt_cnt);
        if (de_cnt != 921600) begin
            $display("[FAIL] HDMI active pixel count mismatch: %0d != 921600", de_cnt);
            errs = errs + 1;
        end
        if (hd_teal_cnt < 800000) begin
            $display("[FAIL] Native HD video pixels missing: %0d", hd_teal_cnt);
            errs = errs + 1;
        end
        if (green_box_cnt < 4000 || yellow_txt_cnt < 500 || hud_txt_cnt < 1000) begin
            $display("[FAIL] OSD overlay pixels missing (box=%0d txt=%0d hud=%0d)",
                     green_box_cnt, yellow_txt_cnt, hud_txt_cnt);
            errs = errs + 1;
        end

        if (errs == 0) begin
            $display("=== ALL 4 HD VIDEO / DDR3 VFB / SHARPEN / HDMI OSD TESTS PASSED (0 ERRORS) ===");
        end else begin
            $fatal(1, "=== VIDEO_HDMI_OSD TESTBENCH FAILED (%0d ERRORS) ===", errs);
        end
        $finish;
    end
endmodule
