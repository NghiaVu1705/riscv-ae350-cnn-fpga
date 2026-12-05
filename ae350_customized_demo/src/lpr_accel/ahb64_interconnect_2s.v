// =============================================================================
// Module  : ahb64_interconnect_2s
// Function: 1-Master to 2-Slave 64-bit AHB-Lite Decoder & Response Mux
//           Sits cleanly between RiscV_AE350_SOC_Top (DDR_* AHB master) and:
//             - Slave 0 (0x0000_0000 - 0x00FF_FFFF): DDR3 Memory Controller (16 MB)
//             - Slave 1 (0x0100_0000 - 0x010A_00FF): LPR CNN Accelerator + Video/HDMI OSD
//             (Note: GW5AST-138B AE350 masks DDR_HADDR[30], so S1 is decoded on bit 24!)
// Target  : Gowin GW5AST-138B @ 100 MHz (single clock domain DDR_HCLK)
// =============================================================================
`timescale 1ns/1ps

module ahb64_interconnect_2s (
    input  wire        HCLK,
    input  wire        HRESETN,

    // Master side (from RiscV_AE350_SOC_Top DDR_* AHB port)
    input  wire [31:0] M_HADDR,
    input  wire [1:0]  M_HTRANS,
    input  wire        M_HWRITE,
    input  wire [2:0]  M_HSIZE,
    input  wire [2:0]  M_HBURST,
    input  wire [63:0] M_HWDATA,
    output wire [63:0] M_HRDATA,
    output wire        M_HREADY,
    output wire        M_HRESP,

    // Slave 0: DDR3 (0x0000_0000 - 0x3FFF_FFFF)
    output wire        S0_HSEL,
    output wire        S0_HREADY_IN,
    input  wire [63:0] S0_HRDATA,
    input  wire        S0_HREADY_OUT,
    input  wire [1:0]  S0_HRESP,

    // Slave 1: LPR CNN Accelerator (0x4000_0000 - 0x7FFF_FFFF)
    output wire        S1_HSEL,
    output wire        S1_HREADY_IN,
    input  wire [63:0] S1_HRDATA,
    input  wire        S1_HREADY_OUT,
    input  wire        S1_HRESP
);

    // Address-phase slave selection (bit 24 selects 0x0100_0000 CNN+Video MMIO region)
    wire addr_sel_s1 = M_HADDR[24];
    wire trans_valid = M_HTRANS[1];

    assign S0_HSEL      = (~addr_sel_s1) & trans_valid;
    assign S1_HSEL      = ( addr_sel_s1) & trans_valid;
    assign S0_HREADY_IN = M_HREADY;
    assign S1_HREADY_IN = M_HREADY;

    // Data-phase slave tracking (latched on every accepted address phase)
    reg data_sel_s1;
    always @(posedge HCLK or negedge HRESETN) begin
        if (!HRESETN) begin
            data_sel_s1 <= 1'b0;
        end else if (M_HREADY) begin
            data_sel_s1 <= trans_valid ? addr_sel_s1 : 1'b0;
        end
    end

    // Response multiplexing
    assign M_HREADY = data_sel_s1 ? S1_HREADY_OUT : S0_HREADY_OUT;
    assign M_HRDATA = data_sel_s1 ? S1_HRDATA     : S0_HRDATA;
    assign M_HRESP  = data_sel_s1 ? S1_HRESP      : S0_HRESP[0];

endmodule
