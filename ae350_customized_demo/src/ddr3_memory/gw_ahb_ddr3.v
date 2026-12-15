// =============================================================================
// File     : gw_ahb_ddr3.v
// Function : 3-Lane DDR3 Arbiter (AE350 AHB64 + 720p60 HDMI VFB_RD + OV5640 VFB_WR)
//            with a clean 4-Phase Level-Req / Level-Ack Asynchronous CDC AHB-Lite
//            Bridge between HCLK (50 MHz) and ddr_clk (100 MHz).
//            - Preserves exact Gowin DDR3_Memory_Interface_Top hierarchy for .cst/.sdc
//            - Enforces >=2-cycle inter-command/inter-lane UI settle matching gw_cmd0
//            - Fixes upper-128-bit write byte mask ({16'hFFFF, req_wmask16_h})
//            - Eliminates all unsynchronized HCLK <-> ddr_clk crossings
// =============================================================================
`timescale 1ns/1ps

//-------------------------------- gw_ahb_ddr3_top -------------------------------//
module gw_ahb_ddr3_top
(
    // DDR3 I/F
    input   wire            DDR3_MEMORY_CLK,    // Memory clock
    input   wire            DDR3_CLK_IN,        // Clock in
    input   wire            DDR3_RSTN,          // Reset
    input   wire            DDR3_LOCK,          // PLL lock
    output  wire            DDR3_STOP,          // PLL stop
    output  wire            DDR3_INIT,          // Initialized
    output  wire    [2:0]   DDR3_BANK,
    output  wire            DDR3_CS_N,
    output  wire            DDR3_RAS_N,
    output  wire            DDR3_CAS_N,
    output  wire            DDR3_WE_N,
    output  wire            DDR3_CK,
    output  wire            DDR3_CK_N,
    output  wire            DDR3_CKE,
    output  wire            DDR3_RESET_N,
    output  wire            DDR3_ODT,
    output  wire    [14:0]  DDR3_ADDR,
    output  wire    [3:0]   DDR3_DM,
    inout   wire    [31:0]  DDR3_DQ,
    inout   wire    [3:0]   DDR3_DQS,
    inout   wire    [3:0]   DDR3_DQS_N,
    // AHB bus I/F
    input   wire            HCLK,
    input   wire            HRESETN,
    input   wire            HSEL,
    input   wire            HREADY_IN,
    input   wire    [31:0]  HADDR,
    input   wire    [2:0]   HSIZE,
    input   wire            HWRITE,
    input   wire    [1:0]   HTRANS,
    input   wire    [2:0]   HBURST,
    input   wire    [63:0]  HWDATA,
    output  wire            HREADY_O,
    output  wire    [1:0]   HRESP,
    output  wire    [63:0]  HRDATA,
    // 256-bit HD Video Framebuffer Sideband (ddr_clk 100 MHz domain)
    output  wire            VFB_DDR_CLK,
    output  wire            VFB_DDR_RSTN,
    output  wire            VFB_CMD_READY,
    output  wire            VFB_WR_DATA_RDY,
    input   wire            VFB_RD_REQ,
    input   wire            VFB_URGENT,
    input   wire            VFB_SNAPSHOT_VALID,
    input   wire    [1:0]   VFB_SNAPSHOT_BANK,
    output  wire            VFB_RD_GRANT,
    input   wire            VFB_RD_DONE,
    input   wire            VFB_RD_CMD_EN,
    input   wire    [28:0]  VFB_RD_ADDR,
    output  wire            VFB_RD_VALID,
    output  wire    [255:0] VFB_RD_DATA,
    input   wire            VFB_WR_REQ,
    output  wire            VFB_WR_GRANT,
    input   wire            VFB_WR_DONE,
    input   wire            VFB_WR_CMD_EN,
    input   wire            VFB_WR_DAT_EN,
    input   wire    [28:0]  VFB_WR_ADDR,
    input   wire    [255:0] VFB_WR_DATA
);

gw_ahb_ddr3 u_gw_ahb_ddr3
(
    .memory_clk                (DDR3_MEMORY_CLK),
    .pll_lock                  (DDR3_LOCK),
    .pll_stop                  (DDR3_STOP),
    .rst_n                     (DDR3_RSTN),
    .ddr_clk_in                (DDR3_CLK_IN),
    .init_calib_complete       (DDR3_INIT),
    .ddr_addr                  (DDR3_ADDR),
    .ddr_ba                    (DDR3_BANK),
    .ddr_cs_n                  (DDR3_CS_N),
    .ddr_ras_n                 (DDR3_RAS_N),
    .ddr_cas_n                 (DDR3_CAS_N),
    .ddr_we_n                  (DDR3_WE_N),
    .ddr_ck                    (DDR3_CK),
    .ddr_ck_n                  (DDR3_CK_N),
    .ddr_cke                   (DDR3_CKE),
    .ddr_dm                    (DDR3_DM),
    .ddr_dq                    (DDR3_DQ),
    .ddr_dqs                   (DDR3_DQS),
    .ddr_dqs_n                 (DDR3_DQS_N),
    .ddr_reset_n               (DDR3_RESET_N),
    .ddr_odt                   (DDR3_ODT),
    .HCLK                      (HCLK),
    .HRESETN                   (HRESETN),
    .HSEL                      (HSEL),
    .HREADY                    (HREADY_IN),
    .HADDR                     (HADDR),
    .HSIZE                     (HSIZE),
    .HWRITE                    (HWRITE),
    .HTRANS                    (HTRANS),
    .HBURST                    (HBURST),
    .HREADY_O                  (HREADY_O),
    .HWDATA                    (HWDATA),
    .HRESP                     (HRESP),
    .HRDATA                    (HRDATA),
    .HSPLIT                    (),
    .vfb_ddr_clk               (VFB_DDR_CLK),
    .vfb_ddr_rstn              (VFB_DDR_RSTN),
    .vfb_cmd_ready             (VFB_CMD_READY),
    .vfb_wr_data_rdy           (VFB_WR_DATA_RDY),
    .vfb_rd_req                (VFB_RD_REQ),
    .vfb_urgent                (VFB_URGENT),
    .vfb_snapshot_valid        (VFB_SNAPSHOT_VALID),
    .vfb_snapshot_bank         (VFB_SNAPSHOT_BANK),
    .vfb_rd_grant              (VFB_RD_GRANT),
    .vfb_rd_done               (VFB_RD_DONE),
    .vfb_rd_cmd_en             (VFB_RD_CMD_EN),
    .vfb_rd_addr               (VFB_RD_ADDR),
    .vfb_rd_valid              (VFB_RD_VALID),
    .vfb_rd_data               (VFB_RD_DATA),
    .vfb_wr_req                (VFB_WR_REQ),
    .vfb_wr_grant              (VFB_WR_GRANT),
    .vfb_wr_done               (VFB_WR_DONE),
    .vfb_wr_cmd_en             (VFB_WR_CMD_EN),
    .vfb_wr_dat_en             (VFB_WR_DAT_EN),
    .vfb_wr_addr               (VFB_WR_ADDR),
    .vfb_wr_data               (VFB_WR_DATA)
);

endmodule


//-------------------------------------- gw_ahb_ddr3 --------------------------------//
module gw_ahb_ddr3
#(
    parameter   LANE_NUM         =  3,
    parameter   BRUST_MODE       =  16,
    parameter   ADDR_WIDTH       =  32,
    parameter   DATA_WIDTH       =  32,
    parameter   BRUST_COUNT      =  20
)
(
    input                       memory_clk,
    input                       pll_lock,
    output                      pll_stop,
    input                       rst_n,
    // AHB bus I/F (HCLK 50 MHz domain)
    input                       HCLK,
    input                       HRESETN,
    input                       HREADY,
    input                       HSEL,
    input             [31 : 0]  HADDR,
    input              [2 : 0]  HSIZE,
    input                       HWRITE,
    input              [1 : 0]  HTRANS,
    input              [2 : 0]  HBURST,
    input             [63 : 0]  HWDATA,
    output                      HREADY_O,
    output             [1 : 0]  HRESP,
    output            [15 : 0]  HSPLIT,
    output            [63 : 0]  HRDATA,
    // DDR Interface
    input                       ddr_clk_in,
    output                      init_calib_complete,
    output             [2 : 0]  ddr_ba,
    output                      ddr_cs_n,
    output                      ddr_ras_n,
    output                      ddr_cas_n,
    output                      ddr_we_n,
    output                      ddr_ck,
    output                      ddr_ck_n,
    output                      ddr_cke,
    output                      ddr_odt,
    output                      ddr_reset_n,
    output            [14 : 0]  ddr_addr,
    output             [3 : 0]  ddr_dm,
    inout             [31 : 0]  ddr_dq,
    inout              [3 : 0]  ddr_dqs,
    inout              [3 : 0]  ddr_dqs_n,
    // 256-bit HD Video Framebuffer Sideband (ddr_clk 100 MHz domain)
    output                      vfb_ddr_clk,
    output                      vfb_ddr_rstn,
    output                      vfb_cmd_ready,
    output                      vfb_wr_data_rdy,
    input                       vfb_rd_req,
    input                       vfb_urgent,
    input                       vfb_snapshot_valid,
    input             [1 : 0]   vfb_snapshot_bank,
    output                      vfb_rd_grant,
    input                       vfb_rd_done,
    input                       vfb_rd_cmd_en,
    input             [28 : 0]  vfb_rd_addr,
    output                      vfb_rd_valid,
    output           [255 : 0]  vfb_rd_data,
    input                       vfb_wr_req,
    output                      vfb_wr_grant,
    input                       vfb_wr_done,
    input                       vfb_wr_cmd_en,
    input                       vfb_wr_dat_en,
    input             [28 : 0]  vfb_wr_addr,
    input            [255 : 0]  vfb_wr_data
);

    // =========================================================================
    // Arbiter State Encodings (ddr_clk 100 MHz domain)
    // =========================================================================
    localparam [3:0] IDLE               = 4'd0;
    localparam [3:0] SELECT_LANE        = 4'd1;
    localparam [3:0] SELECT_LANE_WAIT_1 = 4'd2;
    localparam [3:0] SELECT_LANE_CHK    = 4'd4;
    localparam [3:0] LPDDR_AHB          = 4'd10;
    localparam [3:0] LPDDR_VFB_RD       = 4'd11;
    localparam [3:0] LPDDR_VFB_WR       = 4'd12;

    // =========================================================================
    // DDR3 PHY / Controller UI Wires (preserved names for testbench & SDC)
    // =========================================================================
    wire         ddr_clk;
    wire         lpddr_cmd_ready;
    wire         lpddr_data_ready;
    wire [255:0] lpddr_rd_data_256;
    wire         lpddr_rd_valid;
    wire         lpddr_rd_end;

    reg  [3:0]   c_status;
    reg  [3:0]   n_status;

    // =========================================================================
    // 1. AHB-Lite Slave + 4-Phase CDC Initiator (HCLK 50 MHz domain)
    //    Multi-bit payload registers (req_addr_h, req_write_h, req_wdata_h,
    //    req_wmask16_h) settle for >=1 full HCLK cycle (20 ns) BEFORE req_h
    //    rises, guaranteeing skew-free capture across asynchronous clocks.
    // =========================================================================
    localparam [2:0] H_IDLE     = 3'd0;
    localparam [2:0] H_SETUP    = 3'd1;
    localparam [2:0] H_WLAUNCH  = 3'd2;
    localparam [2:0] H_WAIT_ACK = 3'd3;
    localparam [2:0] H_WAIT_CLR = 3'd4;

    reg  [2:0]  h_state;
    reg         hready_r;
    reg  [63:0] hrdata_r;
    reg         req_h;
    reg  [31:0] req_addr_h;
    reg         req_write_h;
    reg  [2:0]  req_size_h;
    reg  [63:0] req_wdata_h;
    reg  [15:0] req_wmask16_h;

    reg         ack_ddr;
    reg  [63:0] rsp_rdata64_ddr;

    (* syn_preserve = 1 *) reg ack_h_s1;
    (* syn_preserve = 1 *) reg ack_h_s2;

    // Gowin DDR3 wr_data_mask: 1 = masked (protect byte), 0 = write byte.
    function [15:0] calc_ahb_wmask16;
        input [2:0] sz;
        input [3:0] addr_lo;
        reg   [7:0] lane8;
        begin
            case (sz)
                3'b000: lane8 = ~(8'h01 << addr_lo[2:0]);
                3'b001: begin
                    case (addr_lo[2:1])
                        2'b00: lane8 = 8'b1111_1100;
                        2'b01: lane8 = 8'b1111_0011;
                        2'b10: lane8 = 8'b1100_1111;
                        2'b11: lane8 = 8'b0011_1111;
                    endcase
                end
                3'b010:  lane8 = addr_lo[2] ? 8'b0000_1111 : 8'b1111_0000;
                default: lane8 = 8'b0000_0000; // 64-bit write (3'b011)
            endcase
            calc_ahb_wmask16 = addr_lo[3] ? {lane8, 8'hFF} : {8'hFF, lane8};
        end
    endfunction

    always @(posedge HCLK or negedge HRESETN) begin
        if (!HRESETN) begin
            ack_h_s1      <= 1'b0;
            ack_h_s2      <= 1'b0;
            h_state       <= H_IDLE;
            hready_r      <= 1'b1;
            hrdata_r      <= 64'd0;
            req_h         <= 1'b0;
            req_addr_h    <= 32'd0;
            req_write_h   <= 1'b0;
            req_size_h    <= 3'd0;
            req_wdata_h   <= 64'd0;
            req_wmask16_h <= 16'hFFFF;
        end else begin
            ack_h_s1 <= ack_ddr;
            ack_h_s2 <= ack_h_s1;

            case (h_state)
                H_IDLE: begin
                    req_h <= 1'b0;
                    if (HSEL && HREADY && HTRANS[1]) begin
                        req_addr_h  <= HADDR;
                        req_write_h <= HWRITE;
                        req_size_h  <= HSIZE;
                        hready_r    <= 1'b0;
                        h_state     <= H_SETUP;
                    end else begin
                        hready_r <= 1'b1;
                    end
                end

                H_SETUP: begin
                    // First cycle of AHB data phase: HWDATA is now valid for writes.
                    if (req_write_h) begin
                        req_wdata_h   <= HWDATA;
                        req_wmask16_h <= calc_ahb_wmask16(req_size_h, req_addr_h[3:0]);
                        h_state       <= H_WLAUNCH;
                    end else begin
                        // req_addr_h / req_write_h have already been stable for 1 HCLK
                        req_h   <= 1'b1;
                        h_state <= H_WAIT_ACK;
                    end
                end

                H_WLAUNCH: begin
                    // req_wdata_h / req_wmask16_h have now been stable for 1 HCLK
                    req_h   <= 1'b1;
                    h_state <= H_WAIT_ACK;
                end

                H_WAIT_ACK: begin
                    if (ack_h_s2) begin
                        if (!req_write_h)
                            hrdata_r <= rsp_rdata64_ddr;
                        req_h   <= 1'b0;
                        h_state <= H_WAIT_CLR;
                    end
                end

                H_WAIT_CLR: begin
                    if (!ack_h_s2) begin
                        hready_r <= 1'b1;
                        h_state  <= H_IDLE;
                    end
                end

                default: begin
                    req_h    <= 1'b0;
                    hready_r <= 1'b1;
                    h_state  <= H_IDLE;
                end
            endcase
        end
    end

    assign HREADY_O = hready_r;
    assign HRDATA   = hrdata_r;
    assign HRESP    = 2'b00;
    assign HSPLIT   = 16'd0;

    // =========================================================================
    // 2. ddr_clk Reset, CDC Synchronizers & 3-Lane Arbiter (100 MHz domain)
    // =========================================================================
    reg rst_n_d1;
    reg rst_n_d2;
    reg lpddr_rst_n;
    reg lpddr_ready;

    always @(posedge ddr_clk or negedge rst_n) begin
        if (!rst_n) begin
            rst_n_d1    <= 1'b0;
            rst_n_d2    <= 1'b0;
            lpddr_rst_n <= 1'b0;
        end else begin
            rst_n_d1    <= 1'b1;
            rst_n_d2    <= rst_n_d1;
            lpddr_rst_n <= rst_n_d2;
        end
    end

    (* syn_preserve = 1 *) reg [1:0] hresetn_ddr_sync;
    (* syn_preserve = 1 *) reg       req_d_s1;
    (* syn_preserve = 1 *) reg       req_d_s2;
    reg                              vfb_ddr_rstn_r;

    always @(posedge ddr_clk or negedge lpddr_rst_n) begin
        if (!lpddr_rst_n) begin
            lpddr_ready      <= 1'b0;
            hresetn_ddr_sync <= 2'b00;
            vfb_ddr_rstn_r   <= 1'b0;
            req_d_s1         <= 1'b0;
            req_d_s2         <= 1'b0;
        end else begin
            lpddr_ready      <= init_calib_complete;
            hresetn_ddr_sync <= {hresetn_ddr_sync[0], HRESETN};
            vfb_ddr_rstn_r   <= init_calib_complete & hresetn_ddr_sync[1];
            if (!init_calib_complete || !hresetn_ddr_sync[1]) begin
                req_d_s1 <= 1'b0;
                req_d_s2 <= 1'b0;
            end else begin
                req_d_s1 <= req_h;
                req_d_s2 <= req_d_s1;
            end
        end
    end

    localparam [1:0] AHB_D_CMD     = 2'd0;
    localparam [1:0] AHB_D_WAIT_RD = 2'd1;
    localparam [1:0] AHB_D_ACK     = 2'd2;
    localparam [1:0] AHB_D_DONE    = 2'd3;

    reg [1:0]  ahb_st;
    reg [1:0]  ahb_read_quarter_q;
    reg [11:0] ahb_wdog;

    wire ahb_bridge_active = lpddr_ready & hresetn_ddr_sync[1];
    wire ahb_req_w         = ahb_bridge_active & req_d_s2 & (~ack_ddr);
    wire ahb_lane_done     = (c_status == LPDDR_AHB) && (ahb_st == AHB_D_DONE);

    // Fair CPU/Video bandwidth sharing: alternate normally, allow up to 7
    // urgent video bursts per waiting CPU request when FIFOs approach limits.
    reg       ahb_turn;
    reg [2:0] video_grants_while_cpu_waits;
    wire      video_done = ((c_status == LPDDR_VFB_RD) && vfb_rd_done) ||
                           ((c_status == LPDDR_VFB_WR) && vfb_wr_done);

    always @(posedge ddr_clk or negedge lpddr_rst_n) begin
        if (!lpddr_rst_n) begin
            ahb_turn                     <= 1'b0;
            video_grants_while_cpu_waits <= 3'd0;
            c_status                     <= IDLE;
        end else begin
            c_status <= n_status;

            if (c_status == LPDDR_AHB)
                ahb_turn <= 1'b0;
            else if (video_done)
                ahb_turn <= 1'b1;

            if (!ahb_req_w || c_status == LPDDR_AHB)
                video_grants_while_cpu_waits <= 3'd0;
            else if (video_done && video_grants_while_cpu_waits != 3'd7)
                video_grants_while_cpu_waits <= video_grants_while_cpu_waits + 3'd1;
        end
    end

    always @(*) begin
        case (c_status)
            IDLE: begin
                if (lpddr_ready == 1'b1)
                    n_status = SELECT_LANE;
                else
                    n_status = IDLE;
            end

            // 2-cycle inter-lane settle so DDR3_Memory_Interface_Top's
            // registered cmd_ready / wr_data_rdy reflect prior lane's commands
            SELECT_LANE: begin
                n_status = SELECT_LANE_WAIT_1;
            end

            SELECT_LANE_WAIT_1: begin
                n_status = SELECT_LANE_CHK;
            end

            SELECT_LANE_CHK: begin
                if (!lpddr_ready)
                    n_status = IDLE;
                else if (ahb_turn && ahb_req_w && (!vfb_urgent || video_grants_while_cpu_waits == 3'd7))
                    n_status = LPDDR_AHB;
                else if (vfb_rd_req && vfb_ddr_rstn_r)
                    n_status = LPDDR_VFB_RD;
                else if (vfb_wr_req && vfb_ddr_rstn_r)
                    n_status = LPDDR_VFB_WR;
                else if (ahb_req_w)
                    n_status = LPDDR_AHB;
                else
                    n_status = SELECT_LANE_CHK;
            end

            LPDDR_AHB: begin
                if (ahb_lane_done || !ahb_bridge_active)
                    n_status = SELECT_LANE;
                else
                    n_status = LPDDR_AHB;
            end

            LPDDR_VFB_RD: begin
                if (vfb_rd_done || !vfb_ddr_rstn_r)
                    n_status = SELECT_LANE;
                else
                    n_status = LPDDR_VFB_RD;
            end

            LPDDR_VFB_WR: begin
                if (vfb_wr_done || !vfb_ddr_rstn_r)
                    n_status = SELECT_LANE;
                else
                    n_status = LPDDR_VFB_WR;
            end

            default: begin
                n_status = IDLE;
            end
        endcase
    end

    // =========================================================================
    // 3. AHB Lane DDR3 Execution & Snapshot Address Overlay (ddr_clk 100 MHz)
    //    CPU byte offsets in 0x00E0_0000..0x00FF_FFFF index 32-byte RGB565 beats
    //    in the pinned VFB bank when vfb_snapshot_valid==1 and !req_write_h.
    // =========================================================================
    wire is_vfb_rd   = (c_status == LPDDR_VFB_RD);
    wire is_vfb_wr   = (c_status == LPDDR_VFB_WR);
    wire is_ahb_lane = (c_status == LPDDR_AHB);

    wire snapshot_read = vfb_snapshot_valid && (!req_write_h) &&
                         (req_addr_h[31:21] == 11'h007);
    // Normal CPU accesses: every aligned 16-byte CPU block lives in the LOW half (bytes 0..15)
    // of one 32-byte DQ32 BL8 burst (column unit = 4 B, burst base = addr[25:4] * 8 columns).
    // Reads must address the SAME burst as writes and pick the 64-bit half with addr[3].
    // (The previous {addr[25:3],2'b00} read address was inherited from the DQ16/128-bit bridge
    //  and returned unwritten columns for every word with addr[3]=1.)
    wire [28:0] ahb_calc_addr = snapshot_read
                              ? {8'h20, vfb_snapshot_bank, req_addr_h[20:5], 3'b000}
                              : {4'b0000, req_addr_h[25:4], 3'b000};
    wire [1:0]  ahb_calc_qtr  = snapshot_read ? req_addr_h[4:3] : {1'b0, req_addr_h[3]};

    // Local ddr_clk payload capture FFs (latched while ahb_req_w=1 before entering
    // LPDDR_AHB so u_DDR3_Memory_Interface_Top sees 100% STA-timed ddr_clk FFs!)
    reg         ahb_write_d;
    reg  [28:0] ahb_addr_d;
    reg  [63:0] ahb_wdata_d;
    reg  [15:0] ahb_wmask_d;

    wire ahb_in_cmd    = is_ahb_lane && (ahb_st == AHB_D_CMD) && (!ack_ddr) && ahb_bridge_active;
    wire ahb_can_fire  = ahb_in_cmd && (ahb_write_d ? (lpddr_cmd_ready && lpddr_data_ready)
                                                    : lpddr_cmd_ready);
    wire ahb_cmd_en_w  = ahb_can_fire;
    wire ahb_wdat_en_w = ahb_can_fire && ahb_write_d;

    always @(posedge ddr_clk or negedge lpddr_rst_n) begin
        if (!lpddr_rst_n) begin
            ahb_st             <= AHB_D_CMD;
            ack_ddr            <= 1'b0;
            ahb_write_d        <= 1'b0;
            ahb_addr_d         <= 29'd0;
            ahb_wdata_d        <= 64'd0;
            ahb_wmask_d        <= 16'hFFFF;
            ahb_read_quarter_q <= 2'd0;
            ahb_wdog           <= 12'd0;
            rsp_rdata64_ddr    <= 64'd0;
        end else if (!ahb_bridge_active) begin
            ahb_st   <= AHB_D_CMD;
            ack_ddr  <= 1'b0;
            ahb_wdog <= 12'd0;
        end else begin
            if (!req_d_s2)
                ack_ddr <= 1'b0;

            if (!is_ahb_lane) begin
                ahb_st   <= AHB_D_CMD;
                ahb_wdog <= 12'd0;
                if (ahb_req_w) begin
                    ahb_write_d        <= req_write_h;
                    ahb_addr_d         <= ahb_calc_addr;
                    ahb_read_quarter_q <= ahb_calc_qtr;
                    ahb_wdata_d        <= req_wdata_h;
                    ahb_wmask_d        <= req_wmask16_h;
                end
            end else begin
                case (ahb_st)
                    AHB_D_CMD: begin
                        if (ack_ddr) begin
                            ahb_st <= AHB_D_DONE;
                        end else if (ahb_can_fire) begin
                            ahb_wdog <= 12'd0;
                            if (ahb_write_d) begin
                                ack_ddr <= 1'b1;
                                ahb_st  <= AHB_D_DONE;
                            end else begin
                                ahb_st  <= AHB_D_WAIT_RD;
                            end
                        end else if (ahb_wdog == 12'd4095) begin
                            rsp_rdata64_ddr <= 64'd0;
                            ahb_st          <= AHB_D_ACK;
                        end else begin
                            ahb_wdog <= ahb_wdog + 12'd1;
                        end
                    end

                    AHB_D_WAIT_RD: begin
                        if (lpddr_rd_valid) begin
                            rsp_rdata64_ddr <= lpddr_rd_data_256[64*ahb_read_quarter_q +: 64];
                            ahb_st          <= AHB_D_ACK;
                        end else if (ahb_wdog == 12'd4095) begin
                            rsp_rdata64_ddr <= 64'd0;
                            ahb_st          <= AHB_D_ACK;
                        end else begin
                            ahb_wdog <= ahb_wdog + 12'd1;
                        end
                    end

                    AHB_D_ACK: begin
                        // rsp_rdata64_ddr has settled for 1 full ddr_clk cycle (10 ns)
                        ack_ddr <= 1'b1;
                        ahb_st  <= AHB_D_DONE;
                    end

                    AHB_D_DONE: begin
                        ahb_st   <= AHB_D_CMD;
                        ahb_wdog <= 12'd0;
                    end

                    default: ahb_st <= AHB_D_CMD;
                endcase
            end
        end
    end

    // =========================================================================
    // 4. 3-Lane DDR3 User Interface Multiplexer (100% ddr_clk FFs -> DDR3 IP)
    // =========================================================================
    wire [2:0]   ahb_ddr_cmd      = {2'b00, ~ahb_write_d};
    wire [2:0]   ddr_mux_cmd      = is_vfb_rd ? 3'b001        : (is_vfb_wr ? 3'b000        : ahb_ddr_cmd);
    wire         ddr_mux_cmd_en   = is_vfb_rd ? vfb_rd_cmd_en : (is_vfb_wr ? vfb_wr_cmd_en : ahb_cmd_en_w);
    wire [28:0]  ddr_mux_addr     = is_vfb_rd ? vfb_rd_addr   : (is_vfb_wr ? vfb_wr_addr   : ahb_addr_d);
    wire [255:0] ddr_mux_wdata    = is_vfb_wr ? vfb_wr_data   : {128'd0, ahb_wdata_d, ahb_wdata_d};
    wire         ddr_mux_wdata_en = is_vfb_wr ? vfb_wr_dat_en : ahb_wdat_en_w;
    wire [31:0]  ddr_mux_wmask    = is_vfb_wr ? 32'h0000_0000 : {16'hFFFF, ahb_wmask_d};

    assign vfb_ddr_clk     = ddr_clk;
    assign vfb_ddr_rstn    = vfb_ddr_rstn_r;
    assign vfb_cmd_ready   = lpddr_cmd_ready;
    assign vfb_wr_data_rdy = lpddr_data_ready;
    assign vfb_rd_grant    = is_vfb_rd;
    assign vfb_wr_grant    = is_vfb_wr;
    assign vfb_rd_valid    = is_vfb_rd ? lpddr_rd_valid : 1'b0;
    assign vfb_rd_data     = lpddr_rd_data_256;

    // DDR3_Memory_Interface_Top instantiation (exact hierarchy path in .cst/.sdc)
    DDR3_Memory_Interface_Top u_DDR3_Memory_Interface_Top
    (
        .clk                     (ddr_clk_in),
        .pll_stop                (pll_stop),
        .memory_clk              (memory_clk),
        .pll_lock                (pll_lock),
        .rst_n                   (rst_n),
        .cmd_ready               (lpddr_cmd_ready),
        .cmd                     (ddr_mux_cmd),
        .cmd_en                  (ddr_mux_cmd_en),
        .addr                    (ddr_mux_addr),
        .wr_data_rdy             (lpddr_data_ready),
        .wr_data                 (ddr_mux_wdata),
        .wr_data_en              (ddr_mux_wdata_en),
        .wr_data_end             (ddr_mux_wdata_en),
        .wr_data_mask            (ddr_mux_wmask),
        .rd_data                 (lpddr_rd_data_256),
        .rd_data_valid           (lpddr_rd_valid),
        .rd_data_end             (lpddr_rd_end),
        .sr_req                  (1'b0),
        .ref_req                 (1'b0),
        .sr_ack                  (),
        .ref_ack                 (),
        .init_calib_complete     (init_calib_complete),
        .clk_out                 (ddr_clk),
        .ddr_rst                 (),
        .burst                   (1'b1),
        .O_ddr_addr              (ddr_addr),
        .O_ddr_ba                (ddr_ba),
        .O_ddr_cs_n              (ddr_cs_n),
        .O_ddr_ras_n             (ddr_ras_n),
        .O_ddr_cas_n             (ddr_cas_n),
        .O_ddr_we_n              (ddr_we_n),
        .O_ddr_clk               (ddr_ck),
        .O_ddr_clk_n             (ddr_ck_n),
        .O_ddr_cke               (ddr_cke),
        .O_ddr_odt               (ddr_odt),
        .O_ddr_reset_n           (ddr_reset_n),
        .O_ddr_dqm               (ddr_dm),
        .IO_ddr_dq               (ddr_dq),
        .IO_ddr_dqs              (ddr_dqs),
        .IO_ddr_dqs_n            (ddr_dqs_n)
    );

endmodule
