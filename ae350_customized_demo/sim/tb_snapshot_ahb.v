`timescale 1ns/1ps
// AHB master and DDR bridge, using the generated Gowin FIFO simulation netlists.
// Drive only the vendor DDR PHY user interface, with deterministic 256-bit data.
module tb_snapshot_ahb;
    reg ddr_clk=0, hclk=0, reset_n=0;
    always #5 ddr_clk=~ddr_clk;
    always #10 hclk=~hclk;
    reg sel=0, write_access=0, snapshot_valid=0;
    reg [1:0] snapshot_bank=0;
    reg [31:0] addr=0;
    reg [63:0] wdata=0;
    wire hready;
    wire [63:0] rdata;
    reg [2:0] size=1;
    gw_ahb_ddr3 dut(
        .rst_n(reset_n), .HRESETN(reset_n), .HCLK(hclk), .HREADY(hready),
        .HSEL(sel), .HADDR(addr), .HWRITE(write_access), .HSIZE(size),
        .HTRANS({sel,1'b0}), .HBURST(3'd0), .HWDATA(wdata), .HRDATA(rdata), .HREADY_O(hready),
        .vfb_urgent(1'b0), .vfb_rd_req(1'b0), .vfb_wr_req(1'b0),
        .vfb_snapshot_valid(snapshot_valid), .vfb_snapshot_bank(snapshot_bank),
        .vfb_rd_done(1'b0), .vfb_wr_done(1'b0)
    );

    reg [28:0] expected_addr;
    reg expected_write;
    reg [255:0] phy_data=0;
    reg [255:0] shadow_mem [0:1023];
    reg         use_shadow_mem=0;
    reg [11:0] response_pipe=0;
    wire phy_valid = response_pipe[11];
    integer commands=0, si, sc;
    reg [7:0] tick=0;
    wire cmd_ready=(tick[3:0]>3);
    wire data_ready=(tick[2:0]!=2);
    localparam [255:0] PATTERN = {
        16'hff0f,16'hee0e,16'hdd0d,16'hcc0c,16'hbb0b,16'haa0a,16'h9909,16'h8808,
        16'h7707,16'h6606,16'h5505,16'h4404,16'h3303,16'h2202,16'h1101,16'h0000
    };

    always @(posedge ddr_clk) begin
        tick<=tick+1'b1;
        response_pipe <= response_pipe << 1;
        if (reset_n && dut.ddr_mux_cmd_en && !cmd_ready)
            $fatal(1,"Protocol violation: cmd_en asserted while cmd_ready=0");
        if (reset_n && dut.ddr_mux_wdata_en && !data_ready)
            $fatal(1,"Protocol violation: wr_data_en asserted while wr_data_rdy=0");
        if (dut.ddr_mux_cmd_en && cmd_ready) begin
            if (!use_shadow_mem && (dut.ddr_mux_addr !== expected_addr || dut.ddr_mux_cmd !== {2'b00,!expected_write}))
                $fatal(1,"DDR transaction addr=%h expected=%h cmd=%d write=%d",dut.ddr_mux_addr,expected_addr,dut.ddr_mux_cmd,expected_write);
            if (expected_write && (!dut.ddr_mux_wdata_en || dut.ddr_mux_wmask[31:16] !== 16'hFFFF))
                $fatal(1,"AHB write mask/en violation: wdata_en=%b wmask=%h",dut.ddr_mux_wdata_en,dut.ddr_mux_wmask);
            if (use_shadow_mem && dut.ddr_mux_cmd == 3'b000) begin
                for (si = 0; si < 32; si = si + 1)
                    if (!dut.ddr_mux_wmask[si])
                        shadow_mem[dut.ddr_mux_addr[12:3]][8*si +: 8] = dut.ddr_mux_wdata[8*si +: 8];
            end
            commands <= commands+1;
            if (!expected_write) response_pipe[0]<=1;
        end
        if (response_pipe[10]) begin
            if (use_shadow_mem) begin
                // JEDEC BL8 sequential order across 8 x 32-bit columns
                for (sc = 0; sc < 8; sc = sc + 1)
                    phy_data[32*sc +: 32] <= shadow_mem[dut.ddr_mux_addr[12:3]][32*((dut.ddr_mux_addr[2:0] + sc) & 7) +: 32];
            end else begin
                phy_data <= PATTERN;
            end
        end else begin
            phy_data <= {256{1'bx}};
        end
    end
    initial begin
        force dut.ddr_clk = ddr_clk;
        force dut.init_calib_complete = 1'b1;
        force dut.lpddr_cmd_ready = cmd_ready;
        force dut.lpddr_data_ready = data_ready;
        force dut.lpddr_rd_data_256 = phy_data;
        force dut.lpddr_rd_valid = phy_valid;
    end
    task check_access;
        input [31:0] cpu_addr;
        input pinned;
        input [1:0] bank;
        input is_write;
        integer before_count;
        integer halfword;
        reg [63:0] expected_word;
        begin
            @(negedge hclk);
            while (!hready) @(negedge hclk);
            snapshot_valid=pinned;
            snapshot_bank=bank;
            before_count=commands;
            expected_write=is_write;
            if (pinned && !is_write && (cpu_addr>>21)==7) begin
                expected_addr=29'h04000000 + (bank * 29'h80000) + ((cpu_addr & 32'h1fffe0)>>2);
                expected_word=PATTERN[(cpu_addr[4:3]*64)+:64];
            end else begin
                expected_addr=((cpu_addr & 32'h03fffff0)>>1);
                expected_word=is_write ? PATTERN[63:0] : PATTERN[(cpu_addr[3]*64)+:64];
            end
            addr=cpu_addr;
            write_access=is_write;
            sel=1;
            @(negedge hclk);
            sel=0;
            write_access=0;
            addr=0;
            wdata=64'h2928272625242322;
            while (!hready) @(negedge hclk);
            if(!is_write && rdata !== expected_word)
                $fatal(1,"AHB read %h returned %h expected %h",cpu_addr,rdata,expected_word);
            if(!is_write && pinned && cpu_addr[31:21]==7) begin
                halfword=cpu_addr[4:1];
                if (rdata[16*cpu_addr[2:1]+:16] !== PATTERN[16*halfword+:16])
                    $fatal(1,"RGB565 subword lane mismatch at %h",cpu_addr);
                if (size == 2 && rdata[32*cpu_addr[2]+:32] !== PATTERN[32*cpu_addr[4:2]+:32])
                    $fatal(1,"RGB565 pair lane mismatch at %h",cpu_addr);
            end
            while (commands==before_count) @(negedge hclk);
            repeat(12) @(negedge hclk);
            if(commands!=before_count+1) $fatal(1,"DDR command count mismatch");
        end
    endtask
    integer bank_index, pixel_index;
    initial begin
        repeat(8) @(negedge hclk); reset_n=1;
        repeat(20) @(negedge hclk);
        for (bank_index = 0; bank_index < 4; bank_index = bank_index + 1)
            for (pixel_index = 0; pixel_index < 16; pixel_index = pixel_index + 1)
                check_access(32'h00e00a00 + 2*pixel_index, 1'b1, bank_index[1:0], 1'b0);
        check_access(32'h00fc1ffe,1,2,0); // last pixel
        // Aligned pairs used by fetch_hd_gray_span, including the final pair.
        size=2;
        for (bank_index = 0; bank_index < 4; bank_index = bank_index + 1)
            for (pixel_index = 0; pixel_index < 16; pixel_index = pixel_index + 2)
                check_access(32'h00fc1fe0 + 2*pixel_index, 1'b1, bank_index[1:0], 1'b0);
        size=1;
        check_access(32'h00e00018,0,2,0);
        check_access(32'h00001008,1,1,0);
        size=0; check_access(32'h00e00013,1,3,1);
        size=1; check_access(32'h00e00018,1,3,1);
        size=2; check_access(32'h0002000c,1,3,1);
        size=3; check_access(32'h00020018,1,3,1);
        size=1;

        // Back-to-back pipelined AHB snapshot reads (zero idle cycle between transactions)
        @(negedge hclk);
        while (!hready) @(negedge hclk);
        snapshot_valid=1'b1;
        snapshot_bank=2'd1;
        expected_write=1'b0;
        for (pixel_index = 0; pixel_index < 16; pixel_index = pixel_index + 1) begin
            expected_addr = 29'h04000000 + (29'd1 * 29'h80000) + (((32'h00e01000 + 2*pixel_index) & 32'h1fffe0)>>2);
            addr = 32'h00e01000 + 2*pixel_index;
            write_access = 1'b0;
            sel = 1'b1;
            @(posedge hclk);
            while (!hready) @(posedge hclk);
            if (pixel_index > 0) begin
                if (rdata !== PATTERN[(((pixel_index-1)>>2)*64)+:64])
                    $fatal(1,"Pipelined AHB read mismatch at idx %0d: got %h",pixel_index-1,rdata);
            end
            #1;
        end
        sel = 1'b0;
        @(posedge hclk);
        while (!hready) @(posedge hclk);
        if (rdata !== PATTERN[(3*64)+:64])
            $fatal(1,"Final pipelined AHB read mismatch: got %h",rdata);

        // Plain CPU DDR3 write-then-readback covering addr[3]=0 and addr[3]=1 (DQ32 BL8 model)
        use_shadow_mem = 1'b1;
        snapshot_valid = 1'b0;
        size = 3'd2;
        for (pixel_index = 0; pixel_index < 1024; pixel_index = pixel_index + 1)
            shadow_mem[pixel_index] = 256'd0;
        for (pixel_index = 0; pixel_index < 16; pixel_index = pixel_index + 1) begin
            @(negedge hclk); while (!hready) @(negedge hclk);
            addr = 32'h00020000 + 4 * pixel_index;
            write_access = 1'b1;
            expected_write = 1'b1;
            sel = 1'b1;
            @(negedge hclk);
            sel = 1'b0; write_access = 1'b0;
            wdata = {2{32'hA5000000 + pixel_index * 32'h01010101}};
            while (!hready) @(negedge hclk);
            repeat(8) @(negedge hclk);
        end
        for (pixel_index = 0; pixel_index < 16; pixel_index = pixel_index + 1) begin
            @(negedge hclk); while (!hready) @(negedge hclk);
            addr = 32'h00020000 + 4 * pixel_index;
            write_access = 1'b0;
            expected_write = 1'b0;
            sel = 1'b1;
            @(negedge hclk);
            sel = 1'b0;
            while (!hready) @(negedge hclk);
            if (((pixel_index & 1) ? rdata[63:32] : rdata[31:0]) !== (32'hA5000000 + pixel_index * 32'h01010101))
                $fatal(1,"CPU DDR3 write/readback mismatch at word %0d: got %h", pixel_index, rdata);
            repeat(8) @(negedge hclk);
        end
        use_shadow_mem = 1'b0;

        $display("PASS: AHB snapshot reads, CPU DDR3 write/readback (addr[3]=0/1), pipelined reads, wmask isolation");
        $finish;
    end
    initial begin
        #1000000;
        $fatal(1,"AHB timeout at DDR address %h, state %d, commands %d, ready %b",
               expected_addr, dut.c_status, commands, hready);
    end
endmodule
