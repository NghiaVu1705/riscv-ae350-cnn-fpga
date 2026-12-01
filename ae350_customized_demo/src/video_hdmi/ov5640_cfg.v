//==============================================================================
// ov5640_cfg.v -- walks the register look-up table into the sensor over I2C.
//
// Derived from Sipeed's i2c_config.v, with two additions that matter for
// reliability:
//   * a `start` gate so configuration only begins after the sensor's hardware
//     reset has been released and it has had time to boot;
//   * a programmable stall after one chosen LUT entry, so the 5 ms the OV5640
//     data sheet requires after the software reset (reg 0x3008 = 0x82) is
//     actually honoured instead of being left to luck.
//
// The table is terminated by an entry whose device address is 0xFF.
//==============================================================================
`default_nettype none

module ov5640_cfg #(
    parameter integer DELAY_IDX = 1,          // LUT entry after which to stall
    parameter integer DELAY_CYC = 500_000,    // 10 ms @ 50 MHz
    // Bus watchdog.  If a single register write has not completed within this
    // many system clocks the transaction is abandoned: the I2C master is pulsed
    // into reset, `error` is latched, and the table carries on with the next
    // entry.  Without it a bus fault wedges the sequencer forever -- see below.
    //
    // Must comfortably exceed one whole write.  A write is START + 4 bytes +
    // STOP, about 38 SCL periods, and one SCL period is 4*(clk_div_cnt+1)
    // system clocks; at clk_div_cnt = 99 that is ~15200 clocks.  62_500 clocks
    // is 2.5 ms at 25 MHz, roughly 4x margin.
    parameter integer WDT_CYC   = 62_500
) (
    input  wire        clk,
    input  wire        rst,                   // active high
    input  wire        start,
    input  wire [15:0] clk_div_cnt,

    output reg  [9:0]  lut_index,
    input  wire [7:0]  lut_dev_addr,
    input  wire [15:0] lut_reg_addr,
    input  wire [7:0]  lut_reg_data,

    output reg         error,
    output wire        done,

    inout  wire        i2c_scl,
    inout  wire        i2c_sda
);

    wire scl_pad_i, scl_pad_o, scl_padoen_o;
    wire sda_pad_i, sda_pad_o, sda_padoen_o;

    assign sda_pad_i = i2c_sda;
    assign i2c_sda   = ~sda_padoen_o ? sda_pad_o : 1'bz;
    assign scl_pad_i = i2c_scl;
    assign i2c_scl   = ~scl_padoen_o ? scl_pad_o : 1'bz;

    reg        i2c_write_req;
    wire       i2c_write_req_ack;
    wire       err;

    localparam [2:0] S_IDLE  = 3'd0,
                     S_CHECK = 3'd1,
                     S_WRITE = 3'd2,
                     S_DELAY = 3'd3,
                     S_DONE  = 3'd4,
                     S_ABORT = 3'd5;

    reg [2:0]  state;
    reg [31:0] dly;
    reg [31:0] wdt;                           // bus watchdog, counts in S_WRITE
    reg [3:0]  abort_cnt;                     // length of the master reset pulse
    reg        abort_to_delay;                // was the aborted entry DELAY_IDX?

    assign done = (state == S_DONE);

    // Recovery reset for the I2C master.
    //
    // This is what breaks the deadlock.  i2c_master_bit_ctrl stops its clock
    // divider whenever it drives SCL high but reads it back low (`slave_wait`,
    // the clock-stretch detector); if SCL can never rise -- no pull-up, the line
    // shorted low, or the sensor absent and holding the bus -- `clk_en` stays 0
    // and the bit FSM freezes mid-byte, so no cmd_ack ever reaches the byte
    // controller, no i2c_write_req_ack ever reaches this module, and the table
    // never advances.  `rst` is the one input that still gets through: in
    // i2c_master_bit_ctrl it is tested OUTSIDE the `if (clk_en)` guard, and it
    // sits ahead of `slave_wait` in the clock-divider's priority chain.
    wire i2c_rst = rst | (state == S_ABORT);

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state          <= S_IDLE;
            error          <= 1'b0;
            lut_index      <= 10'd0;
            i2c_write_req  <= 1'b0;
            dly            <= 32'd0;
            wdt            <= 32'd0;
            abort_cnt      <= 4'd0;
            abort_to_delay <= 1'b0;
        end else begin
            case (state)
                S_IDLE: begin
                    error     <= 1'b0;
                    lut_index <= 10'd0;
                    wdt       <= 32'd0;
                    if (start) state <= S_CHECK;
                end

                S_CHECK: begin
                    wdt <= 32'd0;
                    if (lut_dev_addr != 8'hFF) begin
                        i2c_write_req <= 1'b1;
                        state         <= S_WRITE;
                    end else begin
                        state <= S_DONE;
                    end
                end

                S_WRITE: begin
                    if (i2c_write_req_ack) begin
                        error         <= err ? 1'b1 : error;
                        i2c_write_req <= 1'b0;
                        wdt           <= 32'd0;
                        if (lut_index == DELAY_IDX) begin
                            dly   <= 32'd0;
                            state <= S_DELAY;
                        end else begin
                            state <= S_CHECK;
                        end
                        lut_index <= lut_index + 10'd1;
                    end else if (wdt >= WDT_CYC) begin
                        // The master never came back.  The bus is stuck, so give
                        // up on this entry instead of waiting forever: flag the
                        // error, reset the master (which releases both pads) and
                        // carry on down the table.
                        error          <= 1'b1;
                        i2c_write_req  <= 1'b0;
                        wdt            <= 32'd0;
                        abort_cnt      <= 4'd15;
                        abort_to_delay <= (lut_index == DELAY_IDX);
                        lut_index      <= lut_index + 10'd1;
                        state          <= S_ABORT;
                    end else begin
                        wdt <= wdt + 32'd1;
                    end
                end

                // Hold the master in reset long enough for both its synchronous
                // and asynchronous reset paths to take, then resume the table.
                S_ABORT: begin
                    if (abort_cnt == 4'd0) begin
                        if (abort_to_delay) begin
                            dly   <= 32'd0;
                            state <= S_DELAY;
                        end else begin
                            state <= S_CHECK;
                        end
                    end else begin
                        abort_cnt <= abort_cnt - 4'd1;
                    end
                end

                S_DELAY: begin
                    if (dly == DELAY_CYC) state <= S_CHECK;
                    else                  dly   <= dly + 32'd1;
                end

                S_DONE: state <= S_DONE;

                default: state <= S_IDLE;
            endcase
        end
    end

    i2c_master_top i2c_master_top_m0 (
        .rst                (i2c_rst),
        .clk                (clk),
        .clk_div_cnt        (clk_div_cnt),

        .scl_pad_i          (scl_pad_i),
        .scl_pad_o          (scl_pad_o),
        .scl_padoen_o       (scl_padoen_o),

        .sda_pad_i          (sda_pad_i),
        .sda_pad_o          (sda_pad_o),
        .sda_padoen_o       (sda_padoen_o),

        .i2c_read_req       (1'b0),
        .i2c_addr_2byte     (1'b1),          // OV5640 uses 16-bit register addresses
        .i2c_read_req_ack   (),
        .i2c_write_req      (i2c_write_req),
        .i2c_write_req_ack  (i2c_write_req_ack),
        .i2c_slave_dev_addr (lut_dev_addr),
        .i2c_slave_reg_addr (lut_reg_addr),
        .i2c_write_data     (lut_reg_data),
        .i2c_read_data      (),
        .error              (err)
    );

endmodule

`default_nettype wire
