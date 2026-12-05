// =============================================================================
// Module  : lpr_cam_capture
// Function: OV5640 PMOD1+PMOD2 DVP Capture + SCCB Config + 1280x720->320x240
//           RGB332 Decimator + 1-BSRAM Gray-Pointer Async CDC FIFO to HCLK.
//           Uses the exact proven OV5640 power/reset/watchdog/720p30 register
//           table from TangMega-138KPro-example/cam_hdmi.
// =============================================================================
`timescale 1ns/1ps

module lpr_cam_async_fifo #(
    parameter DATA_W = 25,
    parameter ADDR_W = 9        // 512 entries = 1 BSRAM (18 Kbit)
) (
    input  wire              wr_clk,
    input  wire              wr_rst_n,
    input  wire              wr_en,
    input  wire [DATA_W-1:0] wr_data,
    output wire              wr_full,

    input  wire              rd_clk,
    input  wire              rd_rst_n,
    input  wire              rd_en,
    output reg  [DATA_W-1:0] rd_data,
    output wire              rd_empty
);
    localparam DEPTH = (1 << ADDR_W);
    (* syn_ramstyle = "block_ram" *) reg [DATA_W-1:0] mem [0:DEPTH-1];

    reg  [ADDR_W:0] wr_bin, wr_gray;
    reg  [ADDR_W:0] rd_bin, rd_gray;
    reg  [ADDR_W:0] rd_gray_s1, rd_gray_s2;
    reg  [ADDR_W:0] wr_gray_s1, wr_gray_s2;

    assign wr_full = (wr_gray == {~rd_gray_s2[ADDR_W:ADDR_W-1], rd_gray_s2[ADDR_W-2:0]});
    wire [ADDR_W:0] wr_bin_next  = wr_bin + {{ADDR_W{1'b0}}, (wr_en & ~wr_full)};
    wire [ADDR_W:0] wr_gray_next = (wr_bin_next >> 1) ^ wr_bin_next;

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
        if (wr_en && !wr_full) begin
            mem[wr_bin[ADDR_W-1:0]] <= wr_data;
        end
    end

    wire [ADDR_W:0] rd_bin_next  = rd_bin + {{ADDR_W{1'b0}}, (rd_en & ~rd_empty)};
    wire [ADDR_W:0] rd_gray_next = (rd_bin_next >> 1) ^ rd_bin_next;
    assign rd_empty = (rd_gray == wr_gray_s2);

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
        rd_data <= mem[rd_bin[ADDR_W-1:0]];
    end
endmodule

module lpr_cam_capture (
    input  wire        clk_50m,        // 50 MHz system clock (for SCCB + power FSM)
    input  wire        rst_n,

    // HCLK (50 MHz) output stream to Framebuffer Port A
    input  wire        hclk,
    input  wire        hresetn,
    input  wire        fb_busy_i,      // 1 = AE350 accessing FB or frozen
    output reg         fb_we_o,
    output reg  [16:0] fb_addr_o,
    output reg  [7:0]  fb_data_o,

    // Status outputs (HCLK domain)
    output wire        i2c_done_o,
    output wire        i2c_err_o,
    output reg         cam_active_o,
    output reg  [7:0]  frame_cnt_o,

    // Full 1280x720 RGB565 native HD pixel stream (cmos_pclk domain -> DDR3 VFB)
    output wire        hd_rst_n_o,
    output wire        hd_vsync_o,
    output reg         hd_frame_bad_o,
    output reg         hd_pix_vld_o,
    output reg  [15:0] hd_pix_data_o,

    // Physical OV5640 PMOD1+PMOD2 pins
    inout  wire        cmos_scl,
    inout  wire        cmos_sda,
    input  wire        cmos_vsync,
    input  wire        cmos_href,
    input  wire        cmos_pclk,
    input  wire [7:0]  cmos_db,
    output wire        cmos_rst_n,
    output wire        cmos_pwdn
);
    // -------------------------------------------------------------------------
    // 1. OV5640 Power/PWDN/Reset + Auto-Retry Watchdog FSM (proven cam_hdmi)
    // -------------------------------------------------------------------------
    localparam [1:0] PW_PWDN   = 2'd0;
    localparam [1:0] PW_RESET  = 2'd1;
    localparam [1:0] PW_SETTLE = 2'd2;
    localparam [1:0] PW_RUN    = 2'd3;

    reg [1:0]  cmos_power_state;
    reg [25:0] cmos_delay_cnt;
    reg [25:0] cmos_retry_cnt;
    reg        cmos_reset_r;
    reg        cmos_pwdn_r;
    reg        cmos_start_cfg;

    wire [9:0]  lut_index;
    wire [31:0] lut_data;
    wire        i2c_done;
    wire        i2c_err;

    assign cmos_rst_n = cmos_reset_r;
    assign cmos_pwdn  = cmos_pwdn_r;

    always @(posedge clk_50m or negedge rst_n) begin
        if (!rst_n) begin
            cmos_power_state <= PW_PWDN;
            cmos_delay_cnt   <= 26'd0;
            cmos_retry_cnt   <= 26'd0;
            cmos_reset_r     <= 1'b0;
            cmos_pwdn_r      <= 1'b1;
            cmos_start_cfg   <= 1'b0;
        end else begin
            case (cmos_power_state)
                PW_PWDN: begin
                    cmos_pwdn_r    <= 1'b1;
                    cmos_reset_r   <= 1'b0;
                    cmos_start_cfg <= 1'b0;
                    if (cmos_delay_cnt == 26'd250_000) begin
                        cmos_delay_cnt   <= 26'd0;
                        cmos_power_state <= PW_RESET;
                    end else begin
                        cmos_delay_cnt <= cmos_delay_cnt + 26'd1;
                    end
                end
                PW_RESET: begin
                    cmos_pwdn_r  <= 1'b0;
                    cmos_reset_r <= 1'b0;
                    if (cmos_delay_cnt == 26'd1_000_000) begin
                        cmos_delay_cnt   <= 26'd0;
                        cmos_power_state <= PW_SETTLE;
                    end else begin
                        cmos_delay_cnt <= cmos_delay_cnt + 26'd1;
                    end
                end
                PW_SETTLE: begin
                    cmos_pwdn_r  <= 1'b0;
                    cmos_reset_r <= 1'b1;
                    if (cmos_delay_cnt == 26'd1_000_000) begin
                        cmos_delay_cnt   <= 26'd0;
                        cmos_power_state <= PW_RUN;
                    end else begin
                        cmos_delay_cnt <= cmos_delay_cnt + 26'd1;
                    end
                end
                default: begin
                    cmos_pwdn_r    <= 1'b0;
                    cmos_reset_r   <= 1'b1;
                    cmos_start_cfg <= 1'b1;
                    if (i2c_done && i2c_err) begin
                        if (cmos_retry_cnt == 26'd50_000_000) begin
                            cmos_retry_cnt   <= 26'd0;
                            cmos_power_state <= PW_PWDN;
                        end else begin
                            cmos_retry_cnt <= cmos_retry_cnt + 26'd1;
                        end
                    end else begin
                        cmos_retry_cnt <= 26'd0;
                    end
                end
            endcase
        end
    end

    lut_ov5640_rgb565 #(
        .HActive        (12'd1280),
        .VActive        (12'd720),
        .HTotal         (13'd1892),
        .VTotal         (13'd740),
        .USE_4vs3_frame ("false")
    ) u_ov5640_lut (
        .lut_index (lut_index),
        .lut_data  (lut_data)
    );

    ov5640_cfg #(
        .DELAY_IDX (1023),
        .DELAY_CYC (0),
        .WDT_CYC   (125_000)
    ) u_ov5640_cfg (
        .rst          (~rst_n || (cmos_power_state != PW_RUN)),
        .start        (cmos_start_cfg),
        .clk          (clk_50m),
        .clk_div_cnt  (16'd99),
        .lut_index    (lut_index),
        .lut_dev_addr (lut_data[31:24]),
        .lut_reg_addr (lut_data[23:8]),
        .lut_reg_data (lut_data[7:0]),
        .error        (i2c_err),
        .done         (i2c_done),
        .i2c_scl      (cmos_scl),
        .i2c_sda      (cmos_sda)
    );

    // Sync i2c status to HCLK
    reg [1:0] i2c_done_sync, i2c_err_sync;
    always @(posedge hclk or negedge hresetn) begin
        if (!hresetn) begin
            i2c_done_sync <= 2'b00;
            i2c_err_sync  <= 2'b00;
        end else begin
            i2c_done_sync <= {i2c_done_sync[0], i2c_done};
            i2c_err_sync  <= {i2c_err_sync[0],  i2c_err};
        end
    end
    assign i2c_done_o = i2c_done_sync[1];
    assign i2c_err_o  = i2c_err_sync[1];

    // -------------------------------------------------------------------------
    // 2. DVP 8-bit -> RGB565 -> 320x240 RGB332 Decimator (single cmos_pclk)
    // -------------------------------------------------------------------------
    reg        pclk_rst_s1, pclk_rst_s2;
    always @(posedge cmos_pclk or negedge rst_n) begin
        if (!rst_n) begin
            pclk_rst_s1 <= 1'b0;
            pclk_rst_s2 <= 1'b0;
        end else begin
            pclk_rst_s1 <= 1'b1;
            pclk_rst_s2 <= pclk_rst_s1;
        end
    end
    wire pclk_rst_n = pclk_rst_s2;
    assign hd_rst_n_o = pclk_rst_n;

    reg        vs_d1, href_d1;
    assign hd_vsync_o = vs_d1;
    reg        hd_line_bad;
    reg        byte_phase;
    reg [7:0]  byte_hi;
    reg [10:0] x_cam;
    reg [7:0]  y_fb;
    reg [1:0]  y_mod3;
    reg        frame_toggle_pclk;

    reg        fifo_wr_en;
    reg [24:0] fifo_wr_data;
    wire       fifo_wr_full;

    // 16-bit RGB565: {byte_hi[7:0], cmos_db[7:0]} -> RGB332: {R[4:2], G[5:3], B[4:3]}
    wire [7:0] rgb332_cur = {byte_hi[7:5], byte_hi[2:0], cmos_db[4:3]};
    wire [16:0] y_fb_mul320 = ({9'd0, y_fb} << 8) + ({9'd0, y_fb} << 6);
    wire [16:0] fb_wr_addr_cur = y_fb_mul320 + {8'd0, x_cam[10:2]};

    always @(posedge cmos_pclk or negedge pclk_rst_n) begin
        if (!pclk_rst_n) begin
            vs_d1             <= 1'b0;
            href_d1           <= 1'b0;
            byte_phase        <= 1'b0;
            byte_hi           <= 8'd0;
            x_cam             <= 11'd0;
            y_fb              <= 8'd0;
            y_mod3            <= 2'd0;
            frame_toggle_pclk <= 1'b0;
            hd_line_bad       <= 1'b0;
            hd_frame_bad_o    <= 1'b1;
            fifo_wr_en        <= 1'b0;
            fifo_wr_data      <= 25'd0;
            hd_pix_vld_o      <= 1'b0;
            hd_pix_data_o     <= 16'd0;
        end else begin
            vs_d1        <= cmos_vsync;
            href_d1      <= cmos_href;
            fifo_wr_en   <= 1'b0;
            hd_pix_vld_o <= 1'b0;

            if (cmos_vsync && !vs_d1) begin
                // Rising edge of VSYNC: start of new frame
                x_cam             <= 11'd0;
                y_fb              <= 8'd0;
                y_mod3            <= 2'd0;
                byte_phase        <= 1'b0;
                frame_toggle_pclk <= ~frame_toggle_pclk;
                hd_frame_bad_o    <= hd_line_bad || href_d1 ||
                                     (y_fb != 8'd240) || (y_mod3 != 2'd0);
                hd_line_bad       <= 1'b0;
            end else if (!cmos_vsync) begin
                if (cmos_href) begin
                    if (!byte_phase) begin
                        byte_hi    <= cmos_db;
                        byte_phase <= 1'b1;
                    end else begin
                        byte_phase <= 1'b0;
                        // Full 1280x720 RGB565 HD stream -> DDR3 triple framebuffer
                        if ((x_cam < 11'd1280) && (y_fb < 8'd240)) begin
                            hd_pix_vld_o  <= 1'b1;
                            hd_pix_data_o <= {byte_hi, cmos_db};
                        end
                        // Decimated 320x240 stream -> AI BSRAM framebuffer
                        if ((x_cam[1:0] == 2'd0) && (y_mod3 == 2'd0) &&
                            (x_cam[10:2] < 9'd320) && (y_fb < 8'd240)) begin
                            fifo_wr_en   <= 1'b1;
                            fifo_wr_data <= {fb_wr_addr_cur, rgb332_cur};
                        end
                        if (x_cam < 11'd1281)
                            x_cam <= x_cam + 11'd1;
                    end
                end else if (href_d1) begin
                    // Falling edge of HREF: end of line
                    if (x_cam != 11'd1280 || byte_phase || y_fb == 8'd240)
                        hd_line_bad <= 1'b1;
                    x_cam      <= 11'd0;
                    byte_phase <= 1'b0;
                    if (y_mod3 == 2'd2) begin
                        y_mod3 <= 2'd0;
                        if (y_fb < 8'd240) y_fb <= y_fb + 8'd1;
                    end else begin
                        y_mod3 <= y_mod3 + 2'd1;
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 3. 1-BSRAM Async CDC FIFO (cmos_pclk -> hclk)
    // -------------------------------------------------------------------------
    wire [24:0] fifo_rd_data;
    wire        fifo_rd_empty;
    wire        fifo_rd_en = (~fifo_rd_empty) & (~fb_busy_i);

    lpr_cam_async_fifo #(.DATA_W(25), .ADDR_W(9)) u_cam_fifo (
        .wr_clk   (cmos_pclk),
        .wr_rst_n (pclk_rst_n),
        .wr_en    (fifo_wr_en),
        .wr_data  (fifo_wr_data),
        .wr_full  (fifo_wr_full),
        .rd_clk   (hclk),
        .rd_rst_n (hresetn),
        .rd_en    (fifo_rd_en),
        .rd_data  (fifo_rd_data),
        .rd_empty (fifo_rd_empty)
    );

    reg fifo_rd_vld;
    always @(posedge hclk or negedge hresetn) begin
        if (!hresetn) begin
            fifo_rd_vld <= 1'b0;
            fb_we_o     <= 1'b0;
            fb_addr_o   <= 17'd0;
            fb_data_o   <= 8'd0;
        end else begin
            fifo_rd_vld <= fifo_rd_en;
            fb_we_o     <= fifo_rd_vld & (~fb_busy_i);
            fb_addr_o   <= fifo_rd_data[24:8];
            fb_data_o   <= fifo_rd_data[7:0];
        end
    end

    // -------------------------------------------------------------------------
    // 4. Frame Counter & Active Camera Watchdog (HCLK = 50 MHz, 1.5s timeout)
    // -------------------------------------------------------------------------
    reg [2:0]  ftog_sync;
    reg [26:0] cam_wdog;

    always @(posedge hclk or negedge hresetn) begin
        if (!hresetn) begin
            ftog_sync    <= 3'b000;
            frame_cnt_o  <= 8'd0;
            cam_wdog     <= 27'd0;
            cam_active_o <= 1'b0;
        end else begin
            ftog_sync <= {ftog_sync[1:0], frame_toggle_pclk};
            if (ftog_sync[2] != ftog_sync[1]) begin
                frame_cnt_o  <= frame_cnt_o + 8'd1;
                cam_wdog     <= 27'd75_000_000;  // 1.5 s @ 50 MHz
                cam_active_o <= 1'b1;
            end else if (cam_wdog != 27'd0) begin
                cam_wdog <= cam_wdog - 27'd1;
            end else begin
                cam_active_o <= 1'b0;
            end
        end
    end
endmodule
