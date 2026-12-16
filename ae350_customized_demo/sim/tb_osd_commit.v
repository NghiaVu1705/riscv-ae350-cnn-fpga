`timescale 1ns/1ps
// Exercise the real HCLK register file and pixel-domain decoder. The PLL,
// camera, memory and serializers are outside this test.
module tb_osd_commit;
    reg hclk=0, pix=0, resetn=0, wr=0, vs=0;
    reg [7:0] addr=0;
    reg [31:0] value=0;
    always #10 hclk = !hclk;
    always #7 pix = !pix;
    lpr_video_hdmi_top dut (
        .clk_50m(hclk), .hclk(hclk), .hresetn(resetn), .rst_n(resetn),
        .ahb_fb_req(1'b0), .ahb_reg_req(wr), .ahb_wr_fire(wr),
        .ahb_reg_addr(addr), .ahb_wdata32(value), .ahb_fb_addr(17'd0)
    );
    task write_reg(input [7:0] a, input [31:0] v);
        begin
            @(negedge hclk); wr=1; addr=a; value=v;
            @(negedge hclk); wr=0;
        end
    endtask
    task blank;
        begin
            @(negedge pix); vs=1;
            repeat (12) @(negedge pix);
            vs=0;
            repeat (3) @(negedge pix);
        end
    endtask
    initial begin
        force dut.video_clk=pix;
        force dut.tmds_lock=1'b1;
        force dut.u_hdmi_osd.vs_w=vs;
        repeat (6) @(negedge pix); resetn=1;
        write_reg('h00, 'h24);
        if (dut.cam_paused !== 0) $fatal(1,"Live BSRAM paused camera");
        write_reg('h10, {16'd80,16'd64});
        write_reg('h14, {16'd151,16'd204});
        write_reg('h18, 'h8ff);
        write_reg('h1c, "DCBA");
        write_reg('h20, "HGFE");
        write_reg('h08, 1);
        blank;
        if (dut.u_hdmi_osd.s_n_box !== 1 || dut.u_hdmi_osd.sx0[0] !== 256 ||
            dut.u_hdmi_osd.sy0[0] !== 240 || dut.u_hdmi_osd.slen[0] !== 8 ||
            dut.u_hdmi_osd.stxt[0][63:0] !== "HGFEDCBA") $fatal(1,"First commit");
        write_reg('h10, {16'd12,16'd35});
        write_reg('h1c, "4321");
        blank;
        if (dut.u_hdmi_osd.sx0[0] !== 256 || dut.u_hdmi_osd.stxt[0][63:0] !== "HGFEDCBA")
            $fatal(1,"Partial update leaked");
        write_reg('h20, "8765");
        write_reg('h08, 1);
        blank;
        if (dut.u_hdmi_osd.sx0[0] !== 140 || dut.u_hdmi_osd.stxt[0][63:0] !== "87654321")
            $fatal(1,"Second commit");
        write_reg('h08, 0);
        blank;
        if (dut.u_hdmi_osd.s_n_box !== 0) $fatal(1,"Clear");
        $display("PASS: atomic OSD commit across asynchronous HCLK/HDMI and live BSRAM");
        $finish;
    end
endmodule
