// =============================================================================
// Module  : lpr_cnn_accel_top
// Function: 64-bit AHB-Lite Slave Wrapper + Unified BSRAMs + 16x9 PE CNN Core
// Address Map (Base = 0x4000_0000 on AE350 DDR AHB bus @ 100 MHz):
//   0x4000_0000 - 0x4000_00FF : MMIO Control/Status Registers
//     +0x00 REG_CTRL      (W)    : bit0=start, bit1=soft_rst
//     +0x04 REG_STATUS    (R/W1C): bit0=busy, bit1=done(W1C), [12:8]=cur_layer, [31:16]=0xA350
//     +0x08 REG_DESC_BASE (R/W)  : [4:0] first layer descriptor index
//     +0x0C REG_N_LAYER   (R/W)  : [5:0] number of layers to execute
//     +0x10 REG_CYCLE_CNT (R)    : 100 MHz clock cycles of last inference
//     +0x14 REG_MAC_CNT   (R)    : total MACs executed in last inference
//     +0x18 REG_VERSION   (R)    : 0x01001009 (v1.0, 16x9 PE)
//     +0x1C REG_SCRATCH   (R/W)  : 32-bit scratch register for bus test
//   0x4001_0000 - 0x4001_03FF : Layer Descriptor RAM (256 x 32-bit = 1 KB)
//   0x4002_0000 - 0x4002_FFFF : Ping Feature Map BSRAM (64 KB, 8/16/32-bit R/W)
//   0x4003_0000 - 0x4003_FFFF : Pong Feature Map BSRAM (64 KB, 8/16/32-bit R/W)
//   0x4004_0000 - 0x4007_FFFF : Weight & Q-Param BSRAM (256 KB, 32-bit R/W)
// =============================================================================
`timescale 1ns/1ps

module lpr_cnn_accel_top #(
    parameter WEIGHT_INIT_FILE = "",
    parameter DESC_INIT_FILE   = ""
) (
    input  wire        HCLK,
    input  wire        HRESETN,

    // 64-bit AHB-Lite Slave interface
    input  wire        HSEL,
    input  wire        HREADY_IN,
    input  wire [31:0] HADDR,
    input  wire [1:0]  HTRANS,
    input  wire        HWRITE,
    input  wire [2:0]  HSIZE,
    input  wire [63:0] HWDATA,
    output wire [63:0] HRDATA,
    output wire        HREADY_OUT,
    output wire        HRESP,

    // Optional status outputs (for debug LED / IRQ)
    output wire        cnn_busy_o,
    output wire        cnn_done_o,

    // Video Camera + HDMI OSD Sub-Slave Sideband (0x4008_0000 - 0x400A_00FF)
    output wire        vid_fb_req_o,
    output wire        vid_reg_req_o,
    output wire        vid_wr_fire_o,
    output wire [16:0] vid_fb_addr_o,
    output wire [7:0]  vid_reg_addr_o,
    output wire [31:0] vid_wdata32_o,
    input  wire [31:0] vid_fb_rdata32_i,
    input  wire [31:0] vid_reg_rdata32_i
);

    // -------------------------------------------------------------------------
    // AHB-Lite Address/Data Phase Pipeline (1 wait state on BSRAM read, 0 on write)
    // -------------------------------------------------------------------------
    wire ahb_req = HSEL & HREADY_IN & HTRANS[1];

    reg        ahb_active;
    reg        ahb_write;
    reg [19:0] ahb_addr;       // lower 20 bits (1 MB region)
    reg [2:0]  ahb_size;
    reg [1:0]  rd_wait_cnt;
    wire       rd_wait = (rd_wait_cnt != 2'd0);

    // Region decoding from HADDR[19:16]
    wire [3:0] req_reg_sel  = HADDR[19:16];
    wire [3:0] data_reg_sel = ahb_addr[19:16];

    // Insert 1 wait state on CNN BSRAM reads, 2 wait states on Video FB reads (DPB + gray8_q reg)
    wire req_is_mem_rd = ahb_req & (~HWRITE) & (req_reg_sel != 4'h0);
    wire req_is_vfb_rd = ahb_req & (~HWRITE) & ((req_reg_sel == 4'h8) | (req_reg_sel == 4'h9));

    always @(posedge HCLK or negedge HRESETN) begin
        if (!HRESETN) begin
            ahb_active  <= 1'b0;
            ahb_write   <= 1'b0;
            ahb_addr    <= 20'd0;
            ahb_size    <= 3'd2;
            rd_wait_cnt <= 2'd0;
        end else if (rd_wait) begin
            // Count down BSRAM/VFB read wait states
            rd_wait_cnt <= rd_wait_cnt - 2'd1;
        end else if (HREADY_IN) begin
            ahb_active  <= ahb_req;
            ahb_write   <= HWRITE;
            ahb_addr    <= HADDR[19:0];
            ahb_size    <= HSIZE;
            rd_wait_cnt <= req_is_vfb_rd ? 2'd2 : (req_is_mem_rd ? 2'd1 : 2'd0);
        end
    end

    assign HREADY_OUT = ~rd_wait;
    assign HRESP      = 1'b0; // OKAY

    // Extract active 32-bit lane from 64-bit HWDATA based on ahb_addr[2]
    wire [31:0] wdata32 = ahb_addr[2] ? HWDATA[63:32] : HWDATA[31:0];

    // Generate 4-bit byte write enables inside the selected 32-bit word
    reg [3:0] byte_en;
    always @(*) begin
        case (ahb_size)
            3'd0: begin // 8-bit byte write
                case (ahb_addr[1:0])
                    2'd0: byte_en = 4'b0001;
                    2'd1: byte_en = 4'b0010;
                    2'd2: byte_en = 4'b0100;
                    2'd3: byte_en = 4'b1000;
                endcase
            end
            3'd1: begin // 16-bit halfword write
                byte_en = ahb_addr[1] ? 4'b1100 : 4'b0011;
            end
            default: begin // 32-bit word write (or 64-bit lower/upper)
                byte_en = 4'b1111;
            end
        endcase
    end

    wire wr_fire = ahb_active & ahb_write & (~rd_wait);

    // -------------------------------------------------------------------------
    // MMIO Registers (Region 0x0: 0x4000_0000 - 0x4000_00FF)
    // -------------------------------------------------------------------------
    reg        start_pulse;
    reg        soft_rst;
    reg        done_sticky;
    reg [4:0]  reg_desc_base;
    reg [5:0]  reg_n_layer;
    reg [31:0] reg_scratch;

    wire        core_busy;
    wire        core_done_pulse;
    wire [4:0]  core_cur_layer;
    wire [31:0] core_cycle_cnt;
    wire [31:0] core_mac_cnt;

    wire status_busy = core_busy | start_pulse;
    assign cnn_busy_o = status_busy;
    assign cnn_done_o = done_sticky;

    always @(posedge HCLK or negedge HRESETN) begin
        if (!HRESETN) begin
            start_pulse   <= 1'b0;
            soft_rst      <= 1'b0;
            done_sticky   <= 1'b0;
            reg_desc_base <= 5'd0;
            reg_n_layer   <= 6'd0;
            reg_scratch   <= 32'h0000_0000;
        end else begin
            start_pulse <= 1'b0;
            soft_rst    <= 1'b0;

            if (core_done_pulse) begin
                done_sticky <= 1'b1;
            end

            if (wr_fire && (data_reg_sel == 4'h0)) begin
                case (ahb_addr[7:2])
                    6'h00: begin // REG_CTRL
                        if (wdata32[0] && !core_busy) begin
                            start_pulse <= 1'b1;
                            done_sticky <= 1'b0;
                        end
                        if (wdata32[1]) begin
                            soft_rst    <= 1'b1;
                            done_sticky <= 1'b0;
                        end
                    end
                    6'h01: begin // REG_STATUS (W1C bit 1)
                        if (wdata32[1]) done_sticky <= 1'b0;
                    end
                    6'h02: reg_desc_base <= wdata32[4:0];
                    6'h03: reg_n_layer   <= wdata32[5:0];
                    6'h07: reg_scratch   <= wdata32;
                    default: ;
                endcase
            end
        end
    end

    reg [31:0] reg_rdata;
    always @(*) begin
        case (ahb_addr[7:2])
            6'h00: reg_rdata = 32'd0;
            6'h01: reg_rdata = {16'hA350, 3'd0, core_cur_layer, 6'd0, done_sticky, status_busy};
            6'h02: reg_rdata = {27'd0, reg_desc_base};
            6'h03: reg_rdata = {26'd0, reg_n_layer};
            6'h04: reg_rdata = core_cycle_cnt;
            6'h05: reg_rdata = core_mac_cnt;
            6'h06: reg_rdata = 32'h0100_1009; // v1.0, 16x9 PE
            6'h07: reg_rdata = reg_scratch;
            default: reg_rdata = 32'd0;
        endcase
    end

    // -------------------------------------------------------------------------
    // Shared BSRAM Banks (Single-Port muxed between AHB and CNN Core)
    // Writes happen on data phase (wr_fire=1, 0 wait states).
    // Reads happen on the 1 wait-state cycle (rd_wait=1), returning valid data
    // on the following HREADY_OUT=1 cycle — zero RAW/pipelining hazards!
    // -------------------------------------------------------------------------
    wire [19:0] mem_ahb_addr = ahb_addr;

    wire        desc_ahb_we   = wr_fire & (data_reg_sel == 4'h1);
    wire [3:0]  ping_ahb_we   = (wr_fire & (data_reg_sel == 4'h2)) ? byte_en : 4'b0000;
    wire [3:0]  pong_ahb_we   = (wr_fire & (data_reg_sel == 4'h3)) ? byte_en : 4'b0000;
    wire [3:0]  weight_ahb_we = (wr_fire & (data_reg_sel >= 4'h4) & (data_reg_sel <= 4'h7)) ? byte_en : 4'b0000;

    wire [31:0] desc_ahb_rd, ping_ahb_rd, pong_ahb_rd, weight_ahb_rd;

    // Core memory wires
    wire [7:0]  core_desc_raddr;
    wire [31:0] core_desc_rdata;
    wire [15:0] core_weight_raddr;
    wire [31:0] core_weight_rdata;
    wire        core_ping_we, core_pong_we;
    wire [15:0] core_ping_baddr, core_pong_baddr;
    wire [7:0]  core_ping_wdata, core_pong_wdata;
    wire [7:0]  core_ping_rdata, core_pong_rdata;

    lpr_desc_ram_1k #(.INIT_FILE(DESC_INIT_FILE)) u_desc_ram (
        .clk        (HCLK),
        .cnn_active (core_busy),
        .ahb_waddr  (mem_ahb_addr[9:2]),
        .ahb_we     (desc_ahb_we),
        .ahb_wdata  (wdata32),
        .ahb_rdata  (desc_ahb_rd),
        .cnn_waddr  (core_desc_raddr),
        .cnn_rdata  (core_desc_rdata)
    );

    lpr_fmap_bank_64k u_ping_ram (
        .clk        (HCLK),
        .cnn_active (core_busy),
        .ahb_waddr  (mem_ahb_addr[15:2]),
        .ahb_we     (ping_ahb_we),
        .ahb_wdata  (wdata32),
        .ahb_rdata  (ping_ahb_rd),
        .cnn_baddr  (core_ping_baddr),
        .cnn_we     (core_ping_we),
        .cnn_wdata  (core_ping_wdata),
        .cnn_rdata  (core_ping_rdata)
    );

    lpr_fmap_bank_64k u_pong_ram (
        .clk        (HCLK),
        .cnn_active (core_busy),
        .ahb_waddr  (mem_ahb_addr[15:2]),
        .ahb_we     (pong_ahb_we),
        .ahb_wdata  (wdata32),
        .ahb_rdata  (pong_ahb_rd),
        .cnn_baddr  (core_pong_baddr),
        .cnn_we     (core_pong_we),
        .cnn_wdata  (core_pong_wdata),
        .cnn_rdata  (core_pong_rdata)
    );

    lpr_weight_ram_256k #(.INIT_FILE(WEIGHT_INIT_FILE)) u_weight_ram (
        .clk        (HCLK),
        .cnn_active (core_busy),
        .ahb_waddr  (mem_ahb_addr[17:2]),
        .ahb_we     (weight_ahb_we),
        .ahb_wdata  (wdata32),
        .ahb_rdata  (weight_ahb_rd),
        .cnn_waddr  (core_weight_raddr),
        .cnn_rdata  (core_weight_rdata)
    );

    // -------------------------------------------------------------------------
    // Autonomous CNN Core Instance
    // -------------------------------------------------------------------------
    lpr_cnn_core #(.PE_OUT(16)) u_cnn_core (
        .clk          (HCLK),
        .rst_n        (HRESETN),
        .start_pulse  (start_pulse),
        .soft_rst     (soft_rst),
        .desc_base    (reg_desc_base),
        .n_layer      (reg_n_layer),
        .busy         (core_busy),
        .done_pulse   (core_done_pulse),
        .cur_layer    (core_cur_layer),
        .cycle_cnt    (core_cycle_cnt),
        .mac_cnt      (core_mac_cnt),
        .desc_raddr   (core_desc_raddr),
        .desc_rdata   (core_desc_rdata),
        .weight_raddr (core_weight_raddr),
        .weight_rdata (core_weight_rdata),
        .ping_we      (core_ping_we),
        .ping_baddr   (core_ping_baddr),
        .ping_wdata   (core_ping_wdata),
        .ping_rdata   (core_ping_rdata),
        .pong_we      (core_pong_we),
        .pong_baddr   (core_pong_baddr),
        .pong_wdata   (core_pong_wdata),
        .pong_rdata   (core_pong_rdata)
    );

    // -------------------------------------------------------------------------
    // Video/HDMI Sub-Slave Sideband Signals (Regions 0x8, 0x9, 0xA)
    // -------------------------------------------------------------------------
    assign vid_fb_req_o   = ahb_active & ((data_reg_sel == 4'h8) | (data_reg_sel == 4'h9));
    assign vid_reg_req_o  = ahb_active & (data_reg_sel == 4'hA);
    assign vid_wr_fire_o  = wr_fire;
    assign vid_fb_addr_o  = ahb_addr[16:0];
    assign vid_reg_addr_o = ahb_addr[7:0];
    assign vid_wdata32_o  = wdata32;

    // -------------------------------------------------------------------------
    // 64-bit AHB Read Data Mux (replicate 32-bit word onto both lanes for safe RV32 access)
    // -------------------------------------------------------------------------
    reg [31:0] rdata32;
    always @(*) begin
        case (data_reg_sel)
            4'h0: rdata32 = reg_rdata;
            4'h1: rdata32 = desc_ahb_rd;
            4'h2: rdata32 = ping_ahb_rd;
            4'h3: rdata32 = pong_ahb_rd;
            4'h4, 4'h5, 4'h6, 4'h7: rdata32 = weight_ahb_rd;
            4'h8, 4'h9: rdata32 = vid_fb_rdata32_i;
            4'hA: rdata32 = vid_reg_rdata32_i;
            default: rdata32 = 32'd0;
        endcase
    end

    assign HRDATA = {rdata32, rdata32};

endmodule
