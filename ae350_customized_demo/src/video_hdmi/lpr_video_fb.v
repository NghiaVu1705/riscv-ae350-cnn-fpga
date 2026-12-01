// =============================================================================
// Module  : lpr_video_fb
// Function: Exact 40-BSRAM (32 + 8) Dual-Clock Framebuffer for 320x240 RGB332
//           - Total pixels: 320 * 240 = 76,800 bytes
//             Bank A: 65,536 x 8-bit (addr[16] == 0) -> 32 BSRAMs
//             Bank B: 16,384 x 8-bit (addr[16] == 1) ->  8 BSRAMs
//           - Port A (clk_a = 50 MHz HCLK): shared Camera write & AE350 R/W
//           - Port B (clk_b = 74 MHz HDMI): dedicated read-only stream (0 tear)
// =============================================================================
`timescale 1ns/1ps

module lpr_video_fb_bank #(
    parameter ADDR_W = 16,
    parameter DEPTH  = 65536
) (
    input  wire              clk_a,
    input  wire              we_a,
    input  wire [ADDR_W-1:0] addr_a,
    input  wire [7:0]        wd_a,
    output reg  [7:0]        rd_a,

    input  wire              clk_b,
    input  wire [ADDR_W-1:0] addr_b,
    output reg  [7:0]        rd_b
);
    (* syn_ramstyle = "block_ram" *) reg [7:0] mem [0:DEPTH-1];

    always @(posedge clk_a) begin
        if (we_a) begin
            mem[addr_a] <= wd_a;
        end else begin
            rd_a <= mem[addr_a];
        end
    end

    always @(posedge clk_b) begin
        rd_b <= mem[addr_b];
    end
endmodule

module lpr_video_fb (
    // Port A: HCLK domain (Camera write / AE350 AHB read or HIL write)
    input  wire        clk_a,
    input  wire        we_a,
    input  wire [16:0] addr_a,
    input  wire [7:0]  wd_a,
    output wire [7:0]  rd_a,

    // Port B: HDMI pixel clock domain (read-only)
    input  wire        clk_b,
    input  wire [16:0] addr_b,
    output wire [7:0]  rd_b
);
    wire       sel_b_a = addr_a[16];
    wire       sel_b_b = addr_b[16];
    wire [7:0] rda_0, rda_1;
    wire [7:0] rdb_0, rdb_1;

    reg sel_b_a_d1;
    reg sel_b_b_d1;

    always @(posedge clk_a) begin
        if (!we_a) sel_b_a_d1 <= sel_b_a;
    end
    always @(posedge clk_b) begin
        sel_b_b_d1 <= sel_b_b;
    end

    lpr_video_fb_bank #(.ADDR_W(16), .DEPTH(65536)) u_bank_a (
        .clk_a  (clk_a),
        .we_a   (we_a & (~sel_b_a)),
        .addr_a (addr_a[15:0]),
        .wd_a   (wd_a),
        .rd_a   (rda_0),
        .clk_b  (clk_b),
        .addr_b (addr_b[15:0]),
        .rd_b   (rdb_0)
    );

    lpr_video_fb_bank #(.ADDR_W(14), .DEPTH(16384)) u_bank_b (
        .clk_a  (clk_a),
        .we_a   (we_a & sel_b_a),
        .addr_a (addr_a[13:0]),
        .wd_a   (wd_a),
        .rd_a   (rda_1),
        .clk_b  (clk_b),
        .addr_b (addr_b[13:0]),
        .rd_b   (rdb_1)
    );

    assign rd_a = sel_b_a_d1 ? rda_1 : rda_0;
    assign rd_b = sel_b_b_d1 ? rdb_1 : rdb_0;
endmodule
