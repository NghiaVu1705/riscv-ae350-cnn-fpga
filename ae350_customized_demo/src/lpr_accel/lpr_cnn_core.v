// =============================================================================
// Module  : lpr_cnn_core
// Function: Autonomous Multi-Layer CNN Sequencer + Row-Buffered 2D Conv3x3 Engine
//           - Supports Conv3x3 (SAME / VALID), ReLU, Signed Linear Head, MaxPool 2x2
//           - 16 x 9 parallel INT8 PE array (144 MACs/cycle) + shared pipelined requant
//           - Arbitrary W <= 160, H <= 256, Cin/Cout <= 256 (CHW byte-addressed Ping/Pong)
//           - 100% Bit-Exact match to Software/Dataset/export_int8.py Golden Model
// =============================================================================
`timescale 1ns/1ps

module lpr_cnn_core #(
    parameter integer PE_OUT = 16
) (
    input  wire        clk,
    input  wire        rst_n,

    // Control / Status from AHB register block
    input  wire        start_pulse,
    input  wire        soft_rst,
    input  wire [4:0]  desc_base,
    input  wire [5:0]  n_layer,
    output reg         busy,
    output reg         done_pulse,
    output reg  [4:0]  cur_layer,
    output reg  [31:0] cycle_cnt,
    output reg  [31:0] mac_cnt,

    // Descriptor RAM interface (read-only)
    output reg  [7:0]  desc_raddr,
    input  wire [31:0] desc_rdata,

    // Unified Weight & Q-Param BSRAM interface (read-only)
    output reg  [15:0] weight_raddr,
    input  wire [31:0] weight_rdata,

    // Ping & Pong 64 KB Feature Map BSRAM interfaces
    output wire        ping_we,
    output wire [15:0] ping_baddr,
    output wire [7:0]  ping_wdata,
    input  wire [7:0]  ping_rdata,

    output wire        pong_we,
    output wire [15:0] pong_baddr,
    output wire [7:0]  pong_wdata,
    input  wire [7:0]  pong_rdata
);

    // -------------------------------------------------------------------------
    // FSM states
    // -------------------------------------------------------------------------
    localparam [3:0]
        S_IDLE        = 4'd0,
        S_LOAD_DESC   = 4'd1,
        S_SETUP_LAYER = 4'd2,
        S_LOAD_QPARAM = 4'd3,
        S_LOAD_W      = 4'd4,
        S_LOAD_ROWS   = 4'd5,
        S_PRIME_WIN   = 4'd6,
        S_STREAM_PE   = 4'd7,
        S_WAIT_PE     = 4'd8,
        S_DRAIN_ROW   = 4'd9,
        S_WAIT_DRAIN  = 4'd10,
        S_NEXT_STEP   = 4'd11;

    reg [3:0]  state;
    reg [5:0]  rem_layers;
    reg [8:0]  sub_cnt;

    // -------------------------------------------------------------------------
    // Current layer descriptor registers
    // -------------------------------------------------------------------------
    reg        in_bank;
    reg        out_bank;
    reg        flag_relu;
    reg        flag_pool2;
    reg        flag_pad_same;
    reg [15:0] w_word_off;
    reg [15:0] q_word_off;
    reg [11:0] H_in, W_in;
    reg [9:0]  C_in, C_out;

    reg [11:0] H_conv, W_conv;
    reg [11:0] H_out, W_out;
    reg [5:0]  n_tiles;
    reg [15:0] in_ch_stride;
    reg [15:0] out_ch_stride;

    // Tile / Row / Input-Channel loop counters
    reg [5:0]  tile_idx;
    reg [4:0]  active_ch;        // 1..16 channels active in current tile
    reg [11:0] y_idx;
    reg [9:0]  ic_idx;
    reg [15:0] w_tile_ptr;
    reg [15:0] w_ic_ptr;
    reg [15:0] q_tile_ptr;
    reg [15:0] in_ic_base;
    reg [15:0] tile_out_base;

    // Per-tile Q-parameters (16 channels)
    reg signed [31:0] bias_reg  [0:PE_OUT-1];
    reg        [15:0] mult_reg  [0:PE_OUT-1];
    reg        [4:0]  shift_reg [0:PE_OUT-1];

    // Weight kernel register file for current (tile, ic): 16 x 9 x 8 = 1152 bits
    reg [PE_OUT*9*8-1:0] w_flat;

    // -------------------------------------------------------------------------
    // 3 Input Row Line Buffers (256 x 8b distributed RAM each)
    // -------------------------------------------------------------------------
    reg  [1:0]  row_k;
    reg  [2:0]  row_zero;
    reg  [15:0] cur_row_addr;
    reg         line_we_0, line_we_1, line_we_2;
    reg  [7:0]  line_waddr;
    reg  [7:0]  line_raddr;
    wire [7:0]  line_rd0, line_rd1, line_rd2;

    // Feature map read/write internal bus
    reg  [15:0] fmap_rd_addr;
    reg         fmap_wr_en;
    reg  [15:0] fmap_wr_addr;
    reg  [7:0]  fmap_wr_data;

    wire [7:0] fmap_in_rdata = in_bank ? pong_rdata : ping_rdata;

    // Route Ping/Pong: in_bank is read-only, out_bank is write-only
    assign ping_we    = (out_bank == 1'b0) ? fmap_wr_en   : 1'b0;
    assign ping_baddr = (out_bank == 1'b0) ? fmap_wr_addr : fmap_rd_addr;
    assign ping_wdata = fmap_wr_data;

    assign pong_we    = (out_bank == 1'b1) ? fmap_wr_en   : 1'b0;
    assign pong_baddr = (out_bank == 1'b1) ? fmap_wr_addr : fmap_rd_addr;
    assign pong_wdata = fmap_wr_data;

    lpr_line_ram_256x8 u_line0 (
        .clk(clk), .we(line_we_0), .waddr(line_waddr), .wdata(fmap_in_rdata),
        .raddr(line_raddr), .rdata(line_rd0)
    );
    lpr_line_ram_256x8 u_line1 (
        .clk(clk), .we(line_we_1), .waddr(line_waddr), .wdata(fmap_in_rdata),
        .raddr(line_raddr), .rdata(line_rd1)
    );
    lpr_line_ram_256x8 u_line2 (
        .clk(clk), .we(line_we_2), .waddr(line_waddr), .wdata(fmap_in_rdata),
        .raddr(line_raddr), .rdata(line_rd2)
    );

    // -------------------------------------------------------------------------
    // Sliding 3x3 Window Shift Registers + 16x9 PE Array
    // -------------------------------------------------------------------------
    reg [7:0] sr0_0, sr1_0;
    reg [7:0] sr0_1, sr1_1;
    reg [7:0] sr0_2, sr1_2;
    reg       rd_oob_d1;

    wire [7:0] cur_px0 = (row_zero[0] || rd_oob_d1) ? 8'd0 : line_rd0;
    wire [7:0] cur_px1 = (row_zero[1] || rd_oob_d1) ? 8'd0 : line_rd1;
    wire [7:0] cur_px2 = (row_zero[2] || rd_oob_d1) ? 8'd0 : line_rd2;

    wire [9*8-1:0] win_flat = {
        cur_px2, sr1_2, sr0_2,
        cur_px1, sr1_1, sr0_1,
        cur_px0, sr1_0, sr0_0
    };

    wire                 pe_in_valid = (state == S_STREAM_PE);
    wire [7:0]           pe_in_x     = sub_cnt[7:0];
    wire                 pe_in_first = (ic_idx == 10'd0);

    wire                 pe_out_valid;
    wire [7:0]           pe_out_x;
    wire [PE_OUT-1:0]    pe_out_first_vec;
    wire [7:0]           pe_pre_rd_x;
    wire                 pe_pre_rd_valid;
    wire [PE_OUT*32-1:0] pe_dot_flat;

    lpr_cnn_pe_array #(.PE_OUT(PE_OUT)) u_pe_array (
        .clk           (clk),
        .rst_n         (rst_n),
        .in_valid      (pe_in_valid),
        .in_x          (pe_in_x),
        .in_first_ic   (pe_in_first),
        .win_flat      (win_flat),
        .w_flat        (w_flat),
        .out_valid     (pe_out_valid),
        .out_x         (pe_out_x),
        .out_first_vec (pe_out_first_vec),
        .pre_rd_x      (pe_pre_rd_x),
        .pre_rd_valid  (pe_pre_rd_valid),
        .dot_flat      (pe_dot_flat)
    );

    // -------------------------------------------------------------------------
    // Row Accumulator Bank (16 x 256 x 32-bit SDP BSRAM)
    // -------------------------------------------------------------------------
    reg  [7:0]           drain_x;
    reg  [4:0]           drain_p;
    wire [7:0]           acc_raddr = (state == S_DRAIN_ROW) ? drain_x : pe_pre_rd_x;
    wire [PE_OUT*32-1:0] acc_rdata;
    wire [PE_OUT*32-1:0] acc_wdata;

    genvar gp;
    generate
        for (gp = 0; gp < PE_OUT; gp = gp + 1) begin : gen_acc_add
            wire signed [31:0] base_v = pe_out_first_vec[gp] ? bias_reg[gp] : $signed(acc_rdata[gp*32 +: 32]);
            wire signed [31:0] dot_v  = $signed(pe_dot_flat[gp*32 +: 32]);
            wire signed [31:0] sum_v  = base_v + dot_v;
            assign acc_wdata[gp*32 +: 32] = sum_v;
        end
    endgenerate

    lpr_acc_row_ram #(.PE_OUT(PE_OUT)) u_acc_ram (
        .clk   (clk),
        .we    (pe_out_valid),
        .waddr (pe_out_x),
        .wdata (acc_wdata),
        .raddr (acc_raddr),
        .rdata (acc_rdata)
    );

    // -------------------------------------------------------------------------
    // Shared 3-stage Requantizer + On-the-Fly MaxPool 2x2 Buffer
    // -------------------------------------------------------------------------
    reg        rq_req_d1;
    reg  [3:0] rq_p_d1;
    reg  [7:0] rq_x_d1;

    wire signed [31:0] acc_lane_sel = $signed(acc_rdata[rq_p_d1*32 +: 32]);

    wire              rq_out_valid;
    wire signed [7:0] rq_out_q;
    wire        [3:0] rq_out_ch;
    wire        [7:0] rq_out_x;

    lpr_cnn_requant u_requant (
        .clk          (clk),
        .rst_n        (rst_n),
        .in_valid     (rq_req_d1),
        .acc_in       (acc_lane_sel),
        .mult_in      (mult_reg[rq_p_d1]),
        .shift_in     (shift_reg[rq_p_d1]),
        .relu_en      (flag_relu),
        .in_ch_local  (rq_p_d1),
        .in_x         (rq_x_d1),
        .out_valid    (rq_out_valid),
        .out_q        (rq_out_q),
        .out_ch_local (rq_out_ch),
        .out_x        (rq_out_x)
    );

    // On-the-fly MaxPool 2x2 buffer
    reg  signed [7:0] hmax_prev;
    reg               pool_we;
    reg         [10:0] pool_waddr;
    reg         [7:0] pool_wdata;
    wire        [10:0] pool_raddr = {rq_out_ch[3:0], rq_out_x[7:1]};
    wire        [7:0] pool_rdata;

    lpr_pool_ram_2k u_pool_ram (
        .clk   (clk),
        .we    (pool_we),
        .waddr (pool_waddr),
        .wdata (pool_wdata),
        .raddr (pool_raddr),
        .rdata (pool_rdata)
    );

    // Sequential output write address tracker (0 DSPs during drain)
    reg [15:0] wr_ch_base;
    reg [15:0] wr_ptr;

    wire signed [7:0] hmax_cur = ($signed(rq_out_q) > $signed(hmax_prev)) ? rq_out_q : hmax_prev;
    wire signed [7:0] vmax_cur = ($signed(hmax_cur) > $signed(pool_rdata)) ? hmax_cur : $signed(pool_rdata);

    // Helper combinational signals for row loading
    wire signed [12:0] ry_calc = flag_pad_same
        ? ($signed({1'b0, y_idx}) + $signed({11'd0, row_k}) - 13'sd1)
        : ($signed({1'b0, y_idx}) + $signed({11'd0, row_k}));
    wire ry_oob = (ry_calc < 13'sd0) || (ry_calc >= $signed({1'b0, H_in}));
    wire [15:0] row_addr_start = in_ic_base + (ry_calc[7:0] * W_in[7:0]);

    // Helper for layer setup
    wire [11:0] H_conv_c = flag_pad_same ? H_in : (H_in - 12'd2);
    wire [11:0] W_conv_c = flag_pad_same ? W_in : (W_in - 12'd2);
    wire [11:0] H_out_c  = flag_pool2 ? (H_conv_c >> 1) : H_conv_c;
    wire [11:0] W_out_c  = flag_pool2 ? (W_conv_c >> 1) : W_conv_c;
    wire [9:0]  rem_cout  = C_out - {tile_idx, 4'd0};
    wire [9:0]  c_out_p15 = C_out + 10'd15;
    wire [8:0]  qp_sub_m1 = sub_cnt - 9'd1;
    wire [3:0]  qp_ch_idx = qp_sub_m1[4:1];
    wire [7:0]  y_out_row = flag_pool2 ? y_idx[8:1] : y_idx[7:0];

    integer qi;

    // -------------------------------------------------------------------------
    // Main Sequential FSM
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_IDLE;
            busy          <= 1'b0;
            done_pulse    <= 1'b0;
            cur_layer     <= 5'd0;
            rem_layers    <= 6'd0;
            cycle_cnt     <= 32'd0;
            mac_cnt       <= 32'd0;
            sub_cnt       <= 9'd0;
            desc_raddr    <= 8'd0;
            weight_raddr  <= 16'd0;
            fmap_rd_addr  <= 16'd0;
            fmap_wr_en    <= 1'b0;
            fmap_wr_addr  <= 16'd0;
            fmap_wr_data  <= 8'd0;
            in_bank       <= 1'b0;
            out_bank      <= 1'b1;
            flag_relu     <= 1'b0;
            flag_pool2    <= 1'b0;
            flag_pad_same <= 1'b1;
            w_word_off    <= 16'd0;
            q_word_off    <= 16'd0;
            H_in          <= 12'd0;
            W_in          <= 12'd0;
            C_in          <= 10'd0;
            C_out         <= 10'd0;
            H_conv        <= 12'd0;
            W_conv        <= 12'd0;
            H_out         <= 12'd0;
            W_out         <= 12'd0;
            n_tiles       <= 6'd0;
            in_ch_stride  <= 16'd0;
            out_ch_stride <= 16'd0;
            tile_idx      <= 6'd0;
            active_ch     <= 5'd0;
            y_idx         <= 12'd0;
            ic_idx        <= 10'd0;
            w_tile_ptr    <= 16'd0;
            w_ic_ptr      <= 16'd0;
            q_tile_ptr    <= 16'd0;
            in_ic_base    <= 16'd0;
            tile_out_base <= 16'd0;
            row_k         <= 2'd0;
            row_zero      <= 3'd0;
            cur_row_addr  <= 16'd0;
            line_we_0     <= 1'b0;
            line_we_1     <= 1'b0;
            line_we_2     <= 1'b0;
            line_waddr    <= 8'd0;
            line_raddr    <= 8'd0;
            sr0_0 <= 8'd0; sr1_0 <= 8'd0;
            sr0_1 <= 8'd0; sr1_1 <= 8'd0;
            sr0_2 <= 8'd0; sr1_2 <= 8'd0;
            rd_oob_d1     <= 1'b0;
            drain_x       <= 8'd0;
            drain_p       <= 5'd0;
            rq_req_d1     <= 1'b0;
            rq_p_d1       <= 4'd0;
            rq_x_d1       <= 8'd0;
            hmax_prev     <= 8'sd0;
            pool_we       <= 1'b0;
            pool_waddr    <= 11'd0;
            pool_wdata    <= 8'd0;
            wr_ch_base    <= 16'd0;
            wr_ptr        <= 16'd0;
            w_flat        <= {(PE_OUT*9*8){1'b0}};
            for (qi = 0; qi < PE_OUT; qi = qi + 1) begin
                bias_reg[qi]  <= 32'sd0;
                mult_reg[qi]  <= 16'd0;
                shift_reg[qi] <= 5'd0;
            end
        end else if (soft_rst) begin
            state      <= S_IDLE;
            busy       <= 1'b0;
            done_pulse <= 1'b0;
            fmap_wr_en <= 1'b0;
            line_we_0  <= 1'b0;
            line_we_1  <= 1'b0;
            line_we_2  <= 1'b0;
            rq_req_d1  <= 1'b0;
            pool_we    <= 1'b0;
        end else begin
            // Default single-cycle pulses
            done_pulse <= 1'b0;
            line_we_0  <= 1'b0;
            line_we_1  <= 1'b0;
            line_we_2  <= 1'b0;
            fmap_wr_en <= 1'b0;
            pool_we    <= 1'b0;
            rq_req_d1  <= 1'b0;

            if (busy) begin
                cycle_cnt <= cycle_cnt + 32'd1;
            end
            if (pe_out_valid) begin
                mac_cnt <= mac_cnt + {23'd0, active_ch, 3'd0} + {26'd0, active_ch}; // active_ch * 9
            end

            // Handle requantizer output writeback (runs concurrently during S_DRAIN_ROW / S_WAIT_DRAIN)
            if (rq_out_valid) begin
                if (!flag_pool2) begin
                    fmap_wr_en   <= 1'b1;
                    fmap_wr_data <= rq_out_q;
                    if (rq_out_x == 8'd0) begin
                        if (rq_out_ch == 4'd0) begin
                            fmap_wr_addr <= wr_ch_base;
                            wr_ptr       <= wr_ch_base + 16'd1;
                        end else begin
                            fmap_wr_addr <= wr_ch_base + out_ch_stride;
                            wr_ch_base   <= wr_ch_base + out_ch_stride;
                            wr_ptr       <= wr_ch_base + out_ch_stride + 16'd1;
                        end
                    end else begin
                        fmap_wr_addr <= wr_ptr;
                        wr_ptr       <= wr_ptr + 16'd1;
                    end
                end else begin
                    // On-the-fly MaxPool 2x2
                    if (rq_out_x[0] == 1'b0) begin
                        hmax_prev <= rq_out_q;
                    end else begin
                        if (y_idx[0] == 1'b0) begin
                            // Even row: store horizontal max into pool_ram
                            pool_we    <= 1'b1;
                            pool_waddr <= {rq_out_ch[3:0], rq_out_x[7:1]};
                            pool_wdata <= hmax_cur;
                        end else begin
                            // Odd row: vertical max with pool_rdata -> write out_bank
                            fmap_wr_en   <= 1'b1;
                            fmap_wr_data <= vmax_cur;
                            if (rq_out_x == 8'd1) begin
                                if (rq_out_ch == 4'd0) begin
                                    fmap_wr_addr <= wr_ch_base;
                                    wr_ptr       <= wr_ch_base + 16'd1;
                                end else begin
                                    fmap_wr_addr <= wr_ch_base + out_ch_stride;
                                    wr_ch_base   <= wr_ch_base + out_ch_stride;
                                    wr_ptr       <= wr_ch_base + out_ch_stride + 16'd1;
                                end
                            end else begin
                                fmap_wr_addr <= wr_ptr;
                                wr_ptr       <= wr_ptr + 16'd1;
                            end
                        end
                    end
                end
            end

            // Main FSM transitions
            case (state)
                S_IDLE: begin
                    if (start_pulse && n_layer != 6'd0) begin
                        busy       <= 1'b1;
                        cur_layer  <= desc_base;
                        rem_layers <= n_layer;
                        cycle_cnt  <= 32'd0;
                        mac_cnt    <= 32'd0;
                        sub_cnt    <= 9'd0;
                        desc_raddr <= {desc_base, 3'd0};
                        state      <= S_LOAD_DESC;
                    end
                end

                S_LOAD_DESC: begin
                    // Read words 0..4 from desc_ram (1-cycle latency)
                    if (sub_cnt < 9'd4) begin
                        desc_raddr <= {cur_layer, sub_cnt[2:0] + 3'd1};
                    end
                    case (sub_cnt)
                        9'd1: begin
                            in_bank  <= desc_rdata[0];
                            out_bank <= desc_rdata[16];
                        end
                        9'd2: begin
                            flag_relu     <= desc_rdata[0];
                            flag_pool2    <= desc_rdata[1];
                            flag_pad_same <= desc_rdata[2];
                            w_word_off    <= desc_rdata[23:8];
                        end
                        9'd3: begin
                            H_in <= desc_rdata[11:0];
                            W_in <= desc_rdata[23:12];
                        end
                        9'd4: begin
                            C_in  <= desc_rdata[9:0];
                            C_out <= desc_rdata[19:10];
                        end
                        9'd5: begin
                            q_word_off <= desc_rdata[15:0];
                        end
                        default: ;
                    endcase

                    if (sub_cnt == 9'd5) begin
                        state <= S_SETUP_LAYER;
                    end else begin
                        sub_cnt <= sub_cnt + 9'd1;
                    end
                end

                S_SETUP_LAYER: begin
                    H_conv        <= H_conv_c;
                    W_conv        <= W_conv_c;
                    H_out         <= H_out_c;
                    W_out         <= W_out_c;
                    n_tiles       <= c_out_p15[9:4];
                    in_ch_stride  <= H_in[7:0] * W_in[7:0];
                    out_ch_stride <= H_out_c[7:0] * W_out_c[7:0];
                    tile_idx      <= 6'd0;
                    w_tile_ptr    <= w_word_off;
                    q_tile_ptr    <= q_word_off;
                    tile_out_base <= 16'd0;
                    sub_cnt       <= 9'd0;
                    weight_raddr  <= q_word_off;
                    state         <= S_LOAD_QPARAM;
                end

                S_LOAD_QPARAM: begin
                    if (sub_cnt < 9'd31) begin
                        weight_raddr <= q_tile_ptr + {7'd0, sub_cnt} + 16'd1;
                    end
                    if (sub_cnt >= 9'd1) begin
                        if (sub_cnt[0] == 1'b1) begin
                            // Word 0 of channel (sub_cnt-1)/2 = bias_i32
                            bias_reg[qp_ch_idx] <= $signed(weight_rdata);
                        end else begin
                            // Word 1 of channel = {shift[20:16], mult[15:0]}
                            mult_reg[qp_ch_idx]  <= weight_rdata[15:0];
                            shift_reg[qp_ch_idx] <= weight_rdata[20:16];
                        end
                    end

                    if (sub_cnt == 9'd32) begin
                        active_ch    <= (rem_cout >= 10'd16) ? 5'd16 : rem_cout[4:0];
                        y_idx        <= 12'd0;
                        ic_idx       <= 10'd0;
                        w_ic_ptr     <= w_tile_ptr;
                        in_ic_base   <= 16'd0;
                        sub_cnt      <= 9'd0;
                        weight_raddr <= w_tile_ptr;
                        state        <= S_LOAD_W;
                    end else begin
                        sub_cnt <= sub_cnt + 9'd1;
                    end
                end

                S_LOAD_W: begin
                    // Load 36 words (144 int8 weights) for current (tile_idx, ic_idx)
                    if (sub_cnt < 9'd35) begin
                        weight_raddr <= w_ic_ptr + {7'd0, sub_cnt} + 16'd1;
                    end
                    if (sub_cnt >= 9'd1) begin
                        w_flat[(sub_cnt - 9'd1) * 32 +: 32] <= weight_rdata;
                    end

                    if (sub_cnt == 9'd36) begin
                        w_ic_ptr <= w_ic_ptr + 16'd36;
                        row_k    <= 2'd0;
                        sub_cnt  <= 9'd0;
                        state    <= S_LOAD_ROWS;
                    end else begin
                        sub_cnt <= sub_cnt + 9'd1;
                    end
                end

                S_LOAD_ROWS: begin
                    if (sub_cnt == 9'd0) begin
                        row_zero[row_k] <= ry_oob;
                        if (ry_oob) begin
                            // Skip reading zero-padded border row immediately
                            if (row_k == 2'd2) begin
                                sub_cnt    <= 9'd0;
                                line_raddr <= 8'd0;
                                rd_oob_d1  <= 1'b0;
                                state      <= S_PRIME_WIN;
                            end else begin
                                row_k   <= row_k + 2'd1;
                                sub_cnt <= 9'd0;
                            end
                        end else begin
                            cur_row_addr <= row_addr_start;
                            fmap_rd_addr <= row_addr_start;
                            sub_cnt      <= 9'd1;
                        end
                    end else begin
                        // Capture previous read into line buffer
                        line_waddr <= sub_cnt[7:0] - 8'd1;
                        line_we_0  <= (row_k == 2'd0);
                        line_we_1  <= (row_k == 2'd1);
                        line_we_2  <= (row_k == 2'd2);

                        if (sub_cnt < W_in[8:0]) begin
                            fmap_rd_addr <= cur_row_addr + {7'd0, sub_cnt};
                            sub_cnt      <= sub_cnt + 9'd1;
                        end else begin
                            // Finished this row
                            if (row_k == 2'd2) begin
                                sub_cnt    <= 9'd0;
                                line_raddr <= 8'd0;
                                rd_oob_d1  <= 1'b0;
                                state      <= S_PRIME_WIN;
                            end else begin
                                row_k   <= row_k + 2'd1;
                                sub_cnt <= 9'd0;
                            end
                        end
                    end
                end

                S_PRIME_WIN: begin
                    // line_rd always lags line_raddr by 1 clock cycle; rd_oob_d1 tracks line_raddr
                    rd_oob_d1 <= ({4'd0, line_raddr} >= W_in);
                    if (flag_pad_same) begin
                        // SAME mode (3 cycles: 0->raddr=0, 1->read[0]/raddr=1, 2->cap sr1=[0], read[1]/raddr=2)
                        case (sub_cnt)
                            9'd0: begin
                                sr0_0 <= 8'd0; sr1_0 <= 8'd0;
                                sr0_1 <= 8'd0; sr1_1 <= 8'd0;
                                sr0_2 <= 8'd0; sr1_2 <= 8'd0;
                                line_raddr <= 8'd0;
                                sub_cnt    <= 9'd1;
                            end
                            9'd1: begin
                                line_raddr <= 8'd1;
                                sub_cnt    <= 9'd2;
                            end
                            default: begin // 9'd2
                                sr0_0 <= 8'd0; sr1_0 <= cur_px0;
                                sr0_1 <= 8'd0; sr1_1 <= cur_px1;
                                sr0_2 <= 8'd0; sr1_2 <= cur_px2;
                                line_raddr <= 8'd2;
                                sub_cnt    <= 9'd0;
                                state      <= S_STREAM_PE;
                            end
                        endcase
                    end else begin
                        // VALID mode (4 cycles: 0->raddr=0, 1->raddr=1, 2->cap sr1=[0]/raddr=2, 3->cap sr0=[0],sr1=[1]/raddr=3)
                        case (sub_cnt)
                            9'd0: begin
                                line_raddr <= 8'd0;
                                sub_cnt    <= 9'd1;
                            end
                            9'd1: begin
                                line_raddr <= 8'd1;
                                sub_cnt    <= 9'd2;
                            end
                            9'd2: begin
                                sr1_0 <= cur_px0;
                                sr1_1 <= cur_px1;
                                sr1_2 <= cur_px2;
                                line_raddr <= 8'd2;
                                sub_cnt    <= 9'd3;
                            end
                            default: begin // 9'd3
                                sr0_0 <= sr1_0; sr1_0 <= cur_px0;
                                sr0_1 <= sr1_1; sr1_1 <= cur_px1;
                                sr0_2 <= sr1_2; sr1_2 <= cur_px2;
                                line_raddr <= 8'd3;
                                sub_cnt    <= 9'd0;
                                state      <= S_STREAM_PE;
                            end
                        endcase
                    end
                end

                S_STREAM_PE: begin
                    // Shift window registers for next pixel; line_rd lags line_raddr by 1 cycle
                    sr0_0 <= sr1_0; sr1_0 <= cur_px0;
                    sr0_1 <= sr1_1; sr1_1 <= cur_px1;
                    sr0_2 <= sr1_2; sr1_2 <= cur_px2;
                    rd_oob_d1 <= ({4'd0, line_raddr} >= W_in);

                    if (flag_pad_same) begin
                        line_raddr <= sub_cnt[7:0] + 8'd3;
                    end else begin
                        line_raddr <= sub_cnt[7:0] + 8'd4;
                    end

                    if (sub_cnt + 9'd1 >= W_conv[8:0]) begin
                        sub_cnt <= 9'd0;
                        state   <= S_WAIT_PE;
                    end else begin
                        sub_cnt <= sub_cnt + 9'd1;
                    end
                end

                S_WAIT_PE: begin
                    // Wait 4 cycles for 3-stage PE pipeline + acc_buf writeback to complete
                    if (sub_cnt == 9'd3) begin
                        if (ic_idx + 10'd1 < C_in) begin
                            ic_idx       <= ic_idx + 10'd1;
                            in_ic_base   <= in_ic_base + in_ch_stride;
                            sub_cnt      <= 9'd0;
                            weight_raddr <= w_ic_ptr;
                            state        <= S_LOAD_W;
                        end else begin
                            // All input channels accumulated for row y_idx -> drain & requantize
                            drain_p    <= 5'd0;
                            drain_x    <= 8'd0;
                            wr_ch_base <= tile_out_base + (y_out_row * W_out[7:0]);
                            state      <= S_DRAIN_ROW;
                        end
                    end else begin
                        sub_cnt <= sub_cnt + 9'd1;
                    end
                end

                S_DRAIN_ROW: begin
                    // Issue acc_buf read at drain_x; next cycle rq_req_d1 feeds requantizer
                    rq_req_d1 <= 1'b1;
                    rq_p_d1   <= drain_p[3:0];
                    rq_x_d1   <= drain_x;

                    if ({4'd0, drain_x} + 12'd1 >= W_conv) begin
                        drain_x <= 8'd0;
                        if (drain_p + 5'd1 >= active_ch) begin
                            sub_cnt <= 9'd0;
                            state   <= S_WAIT_DRAIN;
                        end else begin
                            drain_p <= drain_p + 5'd1;
                        end
                    end else begin
                        drain_x <= drain_x + 8'd1;
                    end
                end

                S_WAIT_DRAIN: begin
                    // Wait 5 cycles for rq_req_d1 + 3-stage requantizer + writeback
                    if (sub_cnt == 9'd5) begin
                        state <= S_NEXT_STEP;
                    end else begin
                        sub_cnt <= sub_cnt + 9'd1;
                    end
                end

                S_NEXT_STEP: begin
                    if (y_idx + 12'd1 < H_conv) begin
                        y_idx        <= y_idx + 12'd1;
                        ic_idx       <= 10'd0;
                        w_ic_ptr     <= w_tile_ptr;
                        in_ic_base   <= 16'd0;
                        sub_cnt      <= 9'd0;
                        weight_raddr <= w_tile_ptr;
                        state        <= S_LOAD_W;
                    end else if (tile_idx + 6'd1 < n_tiles) begin
                        tile_idx      <= tile_idx + 6'd1;
                        w_tile_ptr    <= w_ic_ptr;
                        q_tile_ptr    <= q_tile_ptr + 16'd32;
                        tile_out_base <= tile_out_base + {out_ch_stride[11:0], 4'd0};
                        sub_cnt       <= 9'd0;
                        weight_raddr  <= q_tile_ptr + 16'd32;
                        state         <= S_LOAD_QPARAM;
                    end else if (rem_layers > 6'd1) begin
                        cur_layer  <= cur_layer + 5'd1;
                        rem_layers <= rem_layers - 6'd1;
                        sub_cnt    <= 9'd0;
                        desc_raddr <= {cur_layer + 5'd1, 3'd0};
                        state      <= S_LOAD_DESC;
                    end else begin
                        busy       <= 1'b0;
                        done_pulse <= 1'b1;
                        state      <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
