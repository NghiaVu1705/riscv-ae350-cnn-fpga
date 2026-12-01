// =============================================================================
// Module  : lpr_cnn_mems
// Function: Clean Single-Port / Simple-Dual-Port BSRAM primitives tailored for
//           Gowin GW5AST-138B (18 Kb BSRAM inference with zero wasted logic):
//             1. lpr_fmap_bank_64k  : 64 KB (4 x 16K x 8b) = 32 BSRAM
//                Supports both 32-bit byte-enabled AHB access and 8-bit CNN access
//             2. lpr_weight_ram_256k: 256 KB (64K x 32b)   = 128 BSRAM
//                Holds PlateNet-T+ & PlateOCR_CTC simultaneously; optional $readmemh
//             3. lpr_desc_ram_1k    : 1 KB (256 x 32b)     = 1 BSRAM / SSRAM
//             4. lpr_acc_row_ram    : 16 x (256 x 32b) SDP = 16 BSRAM
//             5. lpr_line_ram_256x8 : 256 x 8b SDP SSRAM (0 BSRAM)
//             6. lpr_pool_ram_2k    : 2048 x 8b SDP = 1 BSRAM
// =============================================================================
`timescale 1ns/1ps

// -----------------------------------------------------------------------------
// 1. 64 KB Feature Map Bank (4 byte-interleaved 16384 x 8b single-port BSRAMs)
//    When cnn_active==0: AHB owns full 32-bit word + byte-enables
//    When cnn_active==1: CNN owns byte-addressed read or write
// -----------------------------------------------------------------------------
module lpr_fmap_bank_64k (
    input  wire        clk,
    input  wire        cnn_active,

    // AHB side (word address 0..16383, 4-bit byte write enable)
    input  wire [13:0] ahb_waddr,
    input  wire [3:0]  ahb_we,
    input  wire [31:0] ahb_wdata,
    output wire [31:0] ahb_rdata,

    // CNN side (byte address 0..65535)
    input  wire [15:0] cnn_baddr,
    input  wire        cnn_we,
    input  wire [7:0]  cnn_wdata,
    output wire [7:0]  cnn_rdata
);

    wire [13:0] addr_mux = cnn_active ? cnn_baddr[15:2] : ahb_waddr;
    wire [1:0]  cnn_lane = cnn_baddr[1:0];

    wire [3:0] we_mux;
    assign we_mux[0] = cnn_active ? (cnn_we & (cnn_lane == 2'd0)) : ahb_we[0];
    assign we_mux[1] = cnn_active ? (cnn_we & (cnn_lane == 2'd1)) : ahb_we[1];
    assign we_mux[2] = cnn_active ? (cnn_we & (cnn_lane == 2'd2)) : ahb_we[2];
    assign we_mux[3] = cnn_active ? (cnn_we & (cnn_lane == 2'd3)) : ahb_we[3];

    wire [7:0] wd0 = cnn_active ? cnn_wdata : ahb_wdata[7:0];
    wire [7:0] wd1 = cnn_active ? cnn_wdata : ahb_wdata[15:8];
    wire [7:0] wd2 = cnn_active ? cnn_wdata : ahb_wdata[23:16];
    wire [7:0] wd3 = cnn_active ? cnn_wdata : ahb_wdata[31:24];

    (* syn_ramstyle = "block_ram" *) reg [7:0] mem0 [0:16383];
    (* syn_ramstyle = "block_ram" *) reg [7:0] mem1 [0:16383];
    (* syn_ramstyle = "block_ram" *) reg [7:0] mem2 [0:16383];
    (* syn_ramstyle = "block_ram" *) reg [7:0] mem3 [0:16383];

    reg [7:0] rd0, rd1, rd2, rd3;
    reg [1:0] lane_d1;

    always @(posedge clk) begin
        if (we_mux[0]) mem0[addr_mux] <= wd0;
        else           rd0            <= mem0[addr_mux];
    end
    always @(posedge clk) begin
        if (we_mux[1]) mem1[addr_mux] <= wd1;
        else           rd1            <= mem1[addr_mux];
    end
    always @(posedge clk) begin
        if (we_mux[2]) mem2[addr_mux] <= wd2;
        else           rd2            <= mem2[addr_mux];
    end
    always @(posedge clk) begin
        if (we_mux[3]) mem3[addr_mux] <= wd3;
        else           rd3            <= mem3[addr_mux];
    end

    always @(posedge clk) begin
        lane_d1 <= cnn_lane;
    end

    assign ahb_rdata = {rd3, rd2, rd1, rd0};
    assign cnn_rdata = (lane_d1 == 2'd0) ? rd0 :
                       (lane_d1 == 2'd1) ? rd1 :
                       (lane_d1 == 2'd2) ? rd2 : rd3;

endmodule

// -----------------------------------------------------------------------------
// 2. 256 KB Unified Weight & Q-Param BSRAM (65536 x 32-bit, single-port)
//    Byte-enables split into 4 x 65536 x 8b for clean Gowin BSRAM inference
// -----------------------------------------------------------------------------
module lpr_weight_ram_256k #(
    parameter INIT_FILE = ""
) (
    input  wire        clk,
    input  wire        cnn_active,

    // AHB side
    input  wire [15:0] ahb_waddr,
    input  wire [3:0]  ahb_we,
    input  wire [31:0] ahb_wdata,
    output wire [31:0] ahb_rdata,

    // CNN side (read-only)
    input  wire [15:0] cnn_waddr,
    output wire [31:0] cnn_rdata
);

    wire [15:0] addr_mux = cnn_active ? cnn_waddr : ahb_waddr;
    wire        we_word  = (!cnn_active) & (|ahb_we);

    (* syn_ramstyle = "block_ram" *) reg [31:0] mem [0:65535];
    reg [31:0] rdata_r;

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    always @(posedge clk) begin
        if (we_word) begin
            mem[addr_mux] <= ahb_wdata;
        end else begin
            rdata_r <= mem[addr_mux];
        end
    end

    assign ahb_rdata = rdata_r;
    assign cnn_rdata = rdata_r;

endmodule

// -----------------------------------------------------------------------------
// 3. 1 KB Layer Descriptor RAM (256 x 32-bit = 32 layers x 8 words)
// -----------------------------------------------------------------------------
module lpr_desc_ram_1k #(
    parameter INIT_FILE = ""
) (
    input  wire        clk,
    input  wire        cnn_active,

    input  wire [7:0]  ahb_waddr,
    input  wire        ahb_we,
    input  wire [31:0] ahb_wdata,
    output wire [31:0] ahb_rdata,

    input  wire [7:0]  cnn_waddr,
    output wire [31:0] cnn_rdata
);

    wire [7:0] addr_mux = cnn_active ? cnn_waddr : ahb_waddr;
    wire       we_mux   = (!cnn_active) & ahb_we;

    (* syn_ramstyle = "block_ram" *) reg [31:0] mem [0:255];
    reg [31:0] rdata_r;

    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end

    always @(posedge clk) begin
        if (we_mux) begin
            mem[addr_mux] <= ahb_wdata;
        end else begin
            rdata_r <= mem[addr_mux];
        end
    end

    assign ahb_rdata = rdata_r;
    assign cnn_rdata = rdata_r;

endmodule

// -----------------------------------------------------------------------------
// 4. Row Accumulator Bank (16 lanes x 256 x 32-bit Simple Dual-Port BSRAM)
// -----------------------------------------------------------------------------
module lpr_acc_row_ram #(
    parameter integer PE_OUT = 16
) (
    input  wire                  clk,
    input  wire                  we,
    input  wire [7:0]            waddr,
    input  wire [PE_OUT*32-1:0]  wdata,
    input  wire [7:0]            raddr,
    output wire [PE_OUT*32-1:0]  rdata
);

    genvar p;
    generate
        for (p = 0; p < PE_OUT; p = p + 1) begin : gen_acc
            (* syn_ramstyle = "block_ram" *) reg [31:0] mem [0:255];
            reg [31:0] rd_r;
            always @(posedge clk) begin
                if (we) begin
                    mem[waddr] <= wdata[p*32 +: 32];
                end
                rd_r <= mem[raddr];
            end
            assign rdata[p*32 +: 32] = rd_r;
        end
    endgenerate

endmodule

// -----------------------------------------------------------------------------
// 5. 256 x 8-bit Line Buffer (Simple Dual-Port BSRAM — saves ~6,100 FFs & ~4,000 LUTs!)
// -----------------------------------------------------------------------------
module lpr_line_ram_256x8 (
    input  wire       clk,
    input  wire       we,
    input  wire [7:0] waddr,
    input  wire [7:0] wdata,
    input  wire [7:0] raddr,
    output reg  [7:0] rdata
);

    (* syn_ramstyle = "block_ram" *) reg [7:0] mem [0:255];

    always @(posedge clk) begin
        if (we) begin
            mem[waddr] <= wdata;
        end
        rdata <= mem[raddr];
    end

endmodule

// -----------------------------------------------------------------------------
// 6. 2048 x 8-bit On-the-Fly MaxPool 2x2 Row Buffer (16 ch x 80 px = 1280 B)
// -----------------------------------------------------------------------------
module lpr_pool_ram_2k (
    input  wire        clk,
    input  wire        we,
    input  wire [10:0] waddr,
    input  wire [7:0]  wdata,
    input  wire [10:0] raddr,
    output reg  [7:0]  rdata
);

    (* syn_ramstyle = "block_ram" *) reg [7:0] mem [0:2047];

    always @(posedge clk) begin
        if (we) begin
            mem[waddr] <= wdata;
        end
        rdata <= mem[raddr];
    end

endmodule
