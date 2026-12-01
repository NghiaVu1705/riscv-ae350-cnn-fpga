// =============================================================================
// Module  : lpr_cnn_requant
// Function: Shared 3-stage pipelined INT32 -> INT8 Requantizer + ReLU + Clamp
//           Exact arithmetic (matches Python Golden Model & C CPU bit-exact):
//             prod    = int48(acc_in) * uint15(mult_in)
//             rnd     = (shift_in > 0) ? (1 << (shift_in - 1)) : 0
//             shifted = (prod + rnd) >>> shift_in    (arithmetic right shift)
//             out_q   = clamp(shifted, relu_en ? 0 : -128, 127)
// PPA Note: Sharing 1 pipelined DSP across row-drain saves 15 DSPs + 15 barrel
//           shifters with <2 ms total latency overhead at 100 MHz.
// =============================================================================
`timescale 1ns/1ps

module lpr_cnn_requant (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               in_valid,
    input  wire signed [31:0] acc_in,
    input  wire        [15:0] mult_in,       // 15-bit positive [0..32767]
    input  wire        [4:0]  shift_in,      // [0..31]
    input  wire               relu_en,
    input  wire        [3:0]  in_ch_local,
    input  wire        [7:0]  in_x,

    output reg                out_valid,
    output reg  signed [7:0]  out_q,
    output reg         [3:0]  out_ch_local,
    output reg         [7:0]  out_x
);

    // Stage 1: Signed 32x16 -> 48-bit multiply
    reg               v_s1;
    reg signed [47:0] prod_s1;
    reg        [4:0]  shift_s1;
    reg               relu_s1;
    reg        [3:0]  ch_s1;
    reg        [7:0]  x_s1;

    wire signed [47:0] acc_ext  = {{16{acc_in[31]}}, acc_in};
    wire signed [47:0] mult_ext = {32'd0, mult_in};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_s1     <= 1'b0;
            prod_s1  <= 48'sd0;
            shift_s1 <= 5'd0;
            relu_s1  <= 1'b0;
            ch_s1    <= 4'd0;
            x_s1     <= 8'd0;
        end else begin
            v_s1     <= in_valid;
            if (in_valid) begin
                prod_s1  <= acc_ext * mult_ext;
                shift_s1 <= shift_in;
                relu_s1  <= relu_en;
                ch_s1    <= in_ch_local;
                x_s1     <= in_x;
            end
        end
    end

    // Stage 2: Half-up rounding + signed arithmetic right shift
    reg               v_s2;
    reg signed [47:0] shifted_s2;
    reg               relu_s2;
    reg        [3:0]  ch_s2;
    reg        [7:0]  x_s2;

    wire signed [47:0] rnd_s1 = (shift_s1 != 5'd0) ? (48'sd1 << (shift_s1 - 5'd1)) : 48'sd0;
    wire signed [47:0] sum_s1 = prod_s1 + rnd_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_s2       <= 1'b0;
            shifted_s2 <= 48'sd0;
            relu_s2    <= 1'b0;
            ch_s2      <= 4'd0;
            x_s2       <= 8'd0;
        end else begin
            v_s2 <= v_s1;
            if (v_s1) begin
                shifted_s2 <= sum_s1 >>> shift_s1;
                relu_s2    <= relu_s1;
                ch_s2      <= ch_s1;
                x_s2       <= x_s1;
            end
        end
    end

    // Stage 3: ReLU + saturation clamp to signed int8
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid    <= 1'b0;
            out_q        <= 8'sd0;
            out_ch_local <= 4'd0;
            out_x        <= 8'd0;
        end else begin
            out_valid <= v_s2;
            if (v_s2) begin
                out_ch_local <= ch_s2;
                out_x        <= x_s2;
                if (relu_s2) begin
                    if (shifted_s2 <= 48'sd0)
                        out_q <= 8'sd0;
                    else if (shifted_s2 >= 48'sd127)
                        out_q <= 8'sd127;
                    else
                        out_q <= shifted_s2[7:0];
                end else begin
                    if (shifted_s2 <= -48'sd128)
                        out_q <= -8'sd128;
                    else if (shifted_s2 >= 48'sd127)
                        out_q <= 8'sd127;
                    else
                        out_q <= shifted_s2[7:0];
                end
            end
        end
    end

endmodule
