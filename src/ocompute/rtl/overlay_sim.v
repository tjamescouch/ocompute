// Runs oc_overlay in Icarus as a device on a pipe. The host writes
// [n32][m32] and n bytes; the bench plays them in, then clocks until m bytes
// have come back.
`timescale 1ns/1ps
module overlay_sim;
  reg clk = 0, rst = 1;
  reg [7:0] rx = 0;
  reg rxv = 0;
  wire rxr;
  wire [7:0] tx;
  wire txv;
  integer n, m, got, i, c, idle;
  oc_overlay dut(.clk(clk), .rst(rst), .rx_data(rx), .rx_valid(rxv), .rx_ready(rxr),
                 .tx_data(tx), .tx_valid(txv), .tx_ready(1'b1));

  task tick; begin
    #1 clk = 1;
    if (txv) begin $write("%02x", tx); got = got + 1; end
    #1 clk = 0;
  end endtask

  function integer word32; input dummy; integer k, b; begin
    word32 = 0;
    for (k = 0; k < 4; k = k + 1) begin
      b = $fgetc(32'h8000_0000);
      if (b < 0) $finish(0);
      word32 = word32 | ((b & 255) << (8 * k));
    end
  end endfunction

  initial begin
    tick; tick; rst = 0; tick;
    forever begin
      n = word32(0); m = word32(0); got = 0;
      for (i = 0; i < n; i = i + 1) begin
        c = $fgetc(32'h8000_0000);
        if (c < 0) $finish(0);
        rx = c; rxv = 1; #0;
        while (!rxr) tick;
        tick;
        rxv = 0;
      end
      idle = 0;
      while (got < m && idle < 1000000) begin tick; idle = idle + 1; end
      $write("\n"); $fflush;
    end
  end
endmodule
