`timescale 1ns/1ps
module tb_fmul_ip_axi;
  reg clk=0, rstn=0; always #5 clk=~clk;
  reg [3:0] awaddr=0, araddr=0; reg awvalid=0, wvalid=0, bready=0, arvalid=0, rready=0;
  reg [31:0] wdata=0; wire awready, wready, bvalid, arready, rvalid; wire [1:0] bresp, rresp; wire [31:0] rdata;
  fmul_ip_slave_lite_v1_0_S00_AXI dut(.S_AXI_ACLK(clk),.S_AXI_ARESETN(rstn),.S_AXI_AWADDR(awaddr),.S_AXI_AWPROT(3'd0),
    .S_AXI_AWVALID(awvalid),.S_AXI_AWREADY(awready),.S_AXI_WDATA(wdata),.S_AXI_WSTRB(4'hF),.S_AXI_WVALID(wvalid),
    .S_AXI_WREADY(wready),.S_AXI_BRESP(bresp),.S_AXI_BVALID(bvalid),.S_AXI_BREADY(bready),.S_AXI_ARADDR(araddr),
    .S_AXI_ARPROT(3'd0),.S_AXI_ARVALID(arvalid),.S_AXI_ARREADY(arready),.S_AXI_RDATA(rdata),.S_AXI_RRESP(rresp),
    .S_AXI_RVALID(rvalid),.S_AXI_RREADY(rready));
  integer errors=0;
  // mode 0: AW and W together ; mode 1: AW first, W 3 cycles later
  task wr(input [3:0] a, input [31:0] d, input integer mode);
    reg awdone, wdone; begin
      awdone=0; wdone=0;
      @(posedge clk); #1 awaddr=a; awvalid=1; wdata=d; if (mode==0) wvalid=1; bready=1;
      while(!(awdone && wdone)) begin
        @(posedge clk);
        if (awvalid && awready) awdone=1;
        if (wvalid && wready) wdone=1;
        #1; if (awdone) awvalid=0; if (wdone) wvalid=0;
        if (mode==1 && awdone && !wdone && !wvalid) begin repeat(3) @(posedge clk); #1 wvalid=1; end
      end
      while(!bvalid) @(posedge clk);
      @(posedge clk); #1 bready=0;
    end endtask
  task rd(input [3:0] a, output [31:0] d); begin
      @(posedge clk); #1 araddr=a; arvalid=1; rready=1;
      @(posedge clk); while(!(arvalid && arready)) @(posedge clk); #1 arvalid=0;
      while(!rvalid) @(posedge clk); d=rdata; @(posedge clk); #1 rready=0;
    end endtask
  task chk(input [3:0] a, input [31:0] exp); reg [31:0] d; begin
      rd(a,d); if (d!==exp) begin errors=errors+1; $display("ERROR reg %h: got %h exp %h",a,d,exp); end
      else $display("ok reg %h = %h",a,d); end endtask
  initial begin
    repeat(4) @(posedge clk); rstn=1; repeat(3) @(posedge clk);
    wr(4'hC,0,0);
    wr(4'h0,32'h3FC00000,0); wr(4'h4,32'h40000000,0); chk(4'h8,32'h40400000);   // 1.5*2
    wr(4'h4,32'hBE800000,0); chk(4'h8,32'hBEC00000);                            // reuse A: 1.5*-0.25
    wr(4'h4,32'h3DCCCCCD,1); chk(4'h8,32'h3E19999A);                            // AW then W: 1.5*0.1
    wr(4'h0,32'h40490FDB,1); wr(4'h4,32'h40490FDB,0); chk(4'h8,32'h411DE9E7);   // pi*pi
    wr(4'h0,32'hBF000000,0); wr(4'h4,32'h00000000,0); chk(4'h8,32'h80000000);   // -0.5*0
    chk(4'hC,5); chk(4'h0,32'hBF000000);
    wr(4'hC,0,0); chk(4'hC,0);
    // back-to-back: B then immediate read
    wr(4'h0,32'h40000000,0); wr(4'h4,32'h40400000,0); chk(4'h8,32'h40C00000);   // 2*3
    if (errors==0) $display("TEST PASSED"); else $display("TEST FAILED %0d", errors);
    $finish;
  end
  initial begin #200000 $display("TIMEOUT"); $finish; end
endmodule
