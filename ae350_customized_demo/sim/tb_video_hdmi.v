// =============================================================================
// Testbench: tb_video_hdmi
// Function : Self-checking RTL verification for OV5640 DVP capture -> async CDC
//            FIFO -> 40-BSRAM 320x240 FB -> 1280x720@60Hz HDMI OSD (box + text).
// =============================================================================
`timescale 1ns/1ps

module tb_video_hdmi;
    reg clk_50m = 1'b0;
    reg hclk    = 1'b0;
    reg vclk    = 1'b0;
    reg pclk    = 1'b0;
    reg rst_n   = 1'b0;

    always #10.0  clk_50m = ~clk_50m; // 50 MHz
    always #10.0  hclk    = ~hclk;    // 50 MHz
    always #6.75  vclk    = ~vclk;    // 74.07 MHz
    always #6.0   pclk    = ~pclk;    // 83.3 MHz (720p30 OV5640 PCLK)

    // Camera capture signals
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

    lpr_cam_capture u_cap (
        .clk_50m      (clk_50m),
        .rst_n        (rst_n),
        .hclk         (hclk),
        .hresetn      (rst_n),
        .fb_busy_i    (fb_busy),
        .fb_we_o      (cam_fb_we),
        .fb_addr_o    (cam_fb_addr),
        .fb_data_o    (cam_fb_data),
        .i2c_done_o   (i2c_done),
        .i2c_err_o    (i2c_err),
        .cam_active_o (cam_active),
        .frame_cnt_o  (frame_cnt),
        .cmos_scl     (cmos_scl),
        .cmos_sda     (cmos_sda),
        .cmos_vsync   (cmos_vsync),
        .cmos_href    (cmos_href),
        .cmos_pclk    (pclk),
        .cmos_db      (cmos_db),
        .cmos_rst_n   (),
        .cmos_pwdn    ()
    );

    // Framebuffer Port A mux (CPU read vs Camera write)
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

    // OSD overlay with 1 detected plate: "59A85353" @ (64, 81)-(204, 151)
    wire       rgb_vs, rgb_hs, rgb_de;
    wire [7:0] rgb_r, rgb_g, rgb_b;

    wire [95:0] txt0 = {
        8'h20, 8'h20, 8'h20, 8'h20,
        "3", "5", "3", "5",
        "8", "A", "9", "5"
    };

    lpr_hdmi_osd u_osd (
        .video_clk      (vclk),
        .rst_n          (rst_n),
        .fb_rd_addr_o   (hdmi_fb_addr),
        .fb_rd_data_i   (hdmi_fb_data),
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

    integer x, y, errs;
    integer de_cnt, green_box_cnt, yellow_txt_cnt, hud_txt_cnt;
    reg [7:0] expected_rgb332;

    initial begin
        errs = 0;
        #100 rst_n = 1'b1;
        #200;

        // 1. Send 6 lines x 16 pixels of a synthetic OV5640 RGB565 frame (tests 4x3 decimator)
        @(posedge pclk); cmos_vsync <= 1'b1;
        repeat (4) @(posedge pclk);
        cmos_vsync <= 1'b0;
        repeat (4) @(posedge pclk);

        for (y = 0; y < 6; y = y + 1) begin
            for (x = 0; x < 16; x = x + 1) begin
                // RGB565: R5 = {y[1:0], 3'b101}, G6 = {x[2:0], 3'b010}, B5 = {2'b11, 3'b000}
                // High byte: {R5[4:0], G6[5:3]} = {y[1:0], 3'b101, x[2:0]}
                // Low  byte: {G6[2:0], B5[4:0]} = {3'b010, 2'b11, 3'b000} = 8'h58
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

        // Wait for async FIFO to drain into framebuffer
        repeat (100) @(posedge hclk);

        if (!cam_active || frame_cnt != 8'd1) begin
            $display("[FAIL] cam_active=%0d frame_cnt=%0d (expected 1, 1)", cam_active, frame_cnt);
            errs = errs + 1;
        end else begin
            $display("[PASS] OV5640 VSYNC detected: cam_active=%0d frame_cnt=%0d", cam_active, frame_cnt);
        end

        // Read back decimated pixels (y_fb=0 -> y=0, x_fb=0..3 -> x=0,4,8,12) and (y_fb=1 -> y=3)
        fb_busy   <= 1'b1;
        cpu_rd_en <= 1'b1;
        for (y = 0; y < 2; y = y + 1) begin
            for (x = 0; x < 4; x = x + 1) begin
                // y_src = y*3, x_src = x*4 -> x_src[2:0] = (x*4)&7 = {x[0], 2'b00}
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
        if (errs == 0) $display("[PASS] OV5640 -> Async CDC FIFO -> 40-BSRAM FB 4x3 decimator 100%% bit-exact!");

        // 2. Scan 1 full 1280x720 HDMI frame (after VSYNC latches OSD boxes)
        @(posedge rgb_vs);
        @(negedge rgb_vs);
        de_cnt         = 0;
        green_box_cnt  = 0;
        yellow_txt_cnt = 0;
        hud_txt_cnt    = 0;
        while (!rgb_vs) begin
            @(posedge vclk);
            if (rgb_de) begin
                de_cnt = de_cnt + 1;
                if (rgb_r == 8'd0 && rgb_g == 8'd255 && rgb_b == 8'd64)
                    green_box_cnt = green_box_cnt + 1;
                if (rgb_r == 8'd255 && rgb_g == 8'd245 && rgb_b == 8'd40)
                    yellow_txt_cnt = yellow_txt_cnt + 1;
                if (rgb_r == 8'd240 && rgb_g == 8'd255 && rgb_b == 8'd80)
                    hud_txt_cnt = hud_txt_cnt + 1;
            end
        end

        $display("[INFO] HDMI 720p Frame: active_px=%0d (exp 921600), box_px=%0d, plate_txt_px=%0d, hud_txt_px=%0d",
                 de_cnt, green_box_cnt, yellow_txt_cnt, hud_txt_cnt);
        if (de_cnt != 921600) begin
            $display("[FAIL] HDMI active pixel count mismatch: %0d != 921600", de_cnt);
            errs = errs + 1;
        end
        if (green_box_cnt < 4000 || yellow_txt_cnt < 500 || hud_txt_cnt < 1000) begin
            $display("[FAIL] OSD overlay pixels missing (box=%0d txt=%0d hud=%0d)",
                     green_box_cnt, yellow_txt_cnt, hud_txt_cnt);
            errs = errs + 1;
        end

        if (errs == 0) begin
            $display("=== VIDEO_HDMI_OSD TESTBENCH PASSED (0 ERRORS) ===");
        end else begin
            $display("=== VIDEO_HDMI_OSD TESTBENCH FAILED (%0d ERRORS) ===", errs);
        end
        $finish;
    end
endmodule
