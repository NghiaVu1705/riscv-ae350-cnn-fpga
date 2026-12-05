// =============================================================================
// Module  : lpr_sharpen_3x3
// Function: Real-Time 1280x720 RGB565 5-Tap Unsharp-Mask Sharpening Filter
//           - Uses 2 x (2048 x 16-bit) BSRAM line buffers = ONLY 4 SDPB
//           - Zero DSPs (pure shift/add):
//               lap = 4*C - (U + D + L + R)
//               out = clamp(C + (lap >>> shift)), shift = 2 or 3
//           - Full-range RGB565 -> RGB888 bit replication ({r5,r5[4:2]}, ...)
//           - 2-stage pipeline on the HDMI pixel clock
// =============================================================================
`timescale 1ns/1ps

module lpr_sharpen_linebuf (
    input  wire        clk,
    input  wire        we,
    input  wire [10:0] waddr,
    input  wire [15:0] din,
    input  wire [10:0] raddr,
    output reg  [15:0] dout
);
    (* syn_ramstyle = "block_ram" *) reg [15:0] mem [0:2047];
    always @(posedge clk) begin
        if (we)
            mem[waddr] <= din;
        dout <= mem[raddr];
    end
endmodule

module lpr_sharpen_3x3 #(
    parameter [10:0] FRAME_WIDTH  = 11'd1280,
    parameter [9:0]  FRAME_HEIGHT = 10'd720
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en_i,          // 1 = sharpen ON, 0 = clean RGB565->RGB888 bypass
    input  wire        soft_i,        // 1 = 1/8 Laplacian, 0 = 1/4
    input  wire        de_i,
    input  wire [10:0] vx_i,          // includes flush column FRAME_WIDTH
    input  wire [9:0]  vy_i,          // includes flush row FRAME_HEIGHT
    input  wire [15:0] pix_i,         // RGB565 aligned with de_i, vx_i, vy_i

    output reg  [7:0]  r8_o,          // aligned 2 cycles after pix_i
    output reg  [7:0]  g8_o,
    output reg  [7:0]  b8_o
);
    // Stage 1: Shift 3x3 column taps on active video (aligned 1 cycle after pix_i)
    reg [15:0] pix_d1;
    reg [15:0] r0_c1, r0_c2;          // bottom row (y):   taps x-1, x-2
    reg [15:0] r1_c1, r1_c2;          // center row (y-1): taps x-1, x-2
    reg [15:0] r2_c1, r2_c2;          // top    row (y-2): taps x-1, x-2
    reg        de_d1;
    reg [10:0] vx_d1;
    reg [9:0]  vy_d1;

    // Two true-SDPB line buffers with separated raddr=vx_i and waddr=vx_d1:
    // - Zero simultaneous read/write address collision on Gowin SDPB (waddr != raddr)!
    // - Both row_m1 (y-1) and row_m2 (y-2) emerge 100% column-aligned at vx_d1!
    wire [15:0] row_m1, row_m2;
    wire [10:0] col_addr = (vx_i < FRAME_WIDTH) ? vx_i : 11'd0;
    wire        line_write = de_d1 && (vx_d1 < FRAME_WIDTH) && (vy_d1 < FRAME_HEIGHT);

    lpr_sharpen_linebuf u_lb0 (
        .clk   (clk),
        .we    (line_write),
        .waddr (vx_d1),
        .din   (pix_d1),
        .raddr (col_addr),
        .dout  (row_m1)
    );

    lpr_sharpen_linebuf u_lb1 (
        .clk   (clk),
        .we    (line_write),
        .waddr (vx_d1),
        .din   (row_m1),
        .raddr (col_addr),
        .dout  (row_m2)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pix_d1 <= 16'd0;
            r0_c1  <= 16'd0; r0_c2 <= 16'd0;
            r1_c1  <= 16'd0; r1_c2 <= 16'd0;
            r2_c1  <= 16'd0; r2_c2 <= 16'd0;
            de_d1  <= 1'b0;
            vx_d1  <= 11'd0;
            vy_d1  <= 10'd0;
        end else begin
            de_d1  <= de_i;
            vx_d1  <= vx_i;
            vy_d1  <= vy_i;
            pix_d1 <= pix_i;
            if (de_d1) begin
                r0_c1 <= pix_d1;  r0_c2 <= r0_c1;
                r1_c1 <= row_m1;  r1_c2 <= r1_c1;
                r2_c1 <= row_m2;  r2_c2 <= r2_c1;
            end
        end
    end

    // Note: At Stage 1 (de_d1):
    //   Current incoming column = x (pix_d1 = (x, y), row_m1 = (x, y-1), row_m2 = (x, y-2))
    //   Previous column         = x-1 (r0_c1 = (x-1, y), r1_c1 = (x-1, y-1), r2_c1 = (x-1, y-2))
    //   Two columns ago         = x-2 (r1_c2 = (x-2, y-1))
    // Center pixel C = r1_c1 = (x-1, y-1)
    // Neighbors: U = r2_c1, D = r0_c1, L = r1_c2, R = row_m1
    wire interior = en_i && (vy_d1 >= 10'd2) && (vx_d1 >= 11'd2) &&
                    (vy_d1 < FRAME_HEIGHT) && (vx_d1 < FRAME_WIDTH);

    // Extract R5, G6, B5
    wire [4:0] cr = r1_c1[15:11], ur = r2_c1[15:11], dr = r0_c1[15:11], lr = r1_c2[15:11], rr = row_m1[15:11];
    wire [5:0] cg = r1_c1[10:5],  ug = r2_c1[10:5],  dg = r0_c1[10:5],  lg = r1_c2[10:5],  rg = row_m1[10:5];
    wire [4:0] cb = r1_c1[4:0],   ub = r2_c1[4:0],   db = r0_c1[4:0],   lb = r1_c2[4:0],   rb = row_m1[4:0];

    // 5-tap Laplacian: 4*C - (U + D + L + R)
    wire signed [8:0] lap_r = $signed({2'b00, cr, 2'b00}) -
                              $signed({4'b0000, ur}) - $signed({4'b0000, dr}) -
                              $signed({4'b0000, lr}) - $signed({4'b0000, rr});
    wire signed [9:0] lap_g = $signed({2'b00, cg, 2'b00}) -
                              $signed({4'b0000, ug}) - $signed({4'b0000, dg}) -
                              $signed({4'b0000, lg}) - $signed({4'b0000, rg});
    wire signed [8:0] lap_b = $signed({2'b00, cb, 2'b00}) -
                              $signed({4'b0000, ub}) - $signed({4'b0000, db}) -
                              $signed({4'b0000, lb}) - $signed({4'b0000, rb});

    wire signed [8:0] boost_r = soft_i ? (lap_r >>> 3) : (lap_r >>> 2);
    wire signed [9:0] boost_g = soft_i ? (lap_g >>> 3) : (lap_g >>> 2);
    wire signed [8:0] boost_b = soft_i ? (lap_b >>> 3) : (lap_b >>> 2);
    wire signed [8:0] sr_raw = $signed({4'b0000, cr}) + boost_r;
    wire signed [9:0] sg_raw = $signed({4'b0000, cg}) + boost_g;
    wire signed [8:0] sb_raw = $signed({4'b0000, cb}) + boost_b;

    wire [4:0] sr_cl = sr_raw[8] ? 5'd0 : (sr_raw > 9'sd31 ? 5'd31 : sr_raw[4:0]);
    wire [5:0] sg_cl = sg_raw[9] ? 6'd0 : (sg_raw > 10'sd63 ? 6'd63 : sg_raw[5:0]);
    wire [4:0] sb_cl = sb_raw[8] ? 5'd0 : (sb_raw > 9'sd31 ? 5'd31 : sb_raw[4:0]);

    // Both paths use the same center sample, including the four borders.
    wire [4:0] out_r5 = interior ? sr_cl : cr;
    wire [5:0] out_g6 = interior ? sg_cl : cg;
    wire [4:0] out_b5 = interior ? sb_cl : cb;

    // Stage 2 output register: full-range bit-replicated RGB888 (true 255 white!)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r8_o <= 8'd0;
            g8_o <= 8'd0;
            b8_o <= 8'd0;
        end else begin
            r8_o <= {out_r5, out_r5[4:2]};
            g8_o <= {out_g6, out_g6[5:4]};
            b8_o <= {out_b5, out_b5[4:2]};
        end
    end
endmodule
