// The whole board design in Icarus, reached only through its serial pins. The
// pipe protocol is overlay_sim.v's, so the same host code drives both.
`timescale 1ns/1ps
module board_sim;
  parameter DIV = 4;
  reg clk = 0, rx = 1;
  wire tx, r, g, b;
  integer n, m, got, i, c, idle, k;
  top #(.DIV(DIV)) dut(.clk25(clk), .btn_n(1'b1), .uart_rx_i(rx), .uart_tx_o(tx), .led_r_n(r), .led_g_n(g), .led_b_n(b));
  always #5 clk = ~clk;

  // an independent receiver: samples the pin mid-bit
  reg [7:0] in;
  integer j;
  always begin
    @(negedge tx);
    repeat (DIV + DIV / 2) @(posedge clk);
    for (j = 0; j < 8; j = j + 1) begin in[j] = tx; repeat (DIV) @(posedge clk); end
    if (tx !== 1'b1) $write("xx"); else $write("%02x", in);
    got = got + 1;
  end

  function integer word32; input dummy; integer q, v; begin
    word32 = 0;
    for (q = 0; q < 4; q = q + 1) begin
      v = $fgetc(32'h8000_0000);
      if (v < 0) $finish(0);
      word32 = word32 | ((v & 255) << (8 * q));
    end
  end endfunction

  initial begin
    got = 0;
    repeat (40) @(posedge clk);
    forever begin
      n = word32(0); m = word32(0); got = 0;
      for (i = 0; i < n; i = i + 1) begin
        c = $fgetc(32'h8000_0000);
        if (c < 0) $finish(0);
        rx = 0; repeat (DIV) @(posedge clk);
        for (k = 0; k < 8; k = k + 1) begin rx = c[k]; repeat (DIV) @(posedge clk); end
        rx = 1; repeat (DIV) @(posedge clk);
      end
      idle = 0;
      while (got < m && idle < 1000000) begin @(posedge clk); idle = idle + 1; end
      if (!r) $write("lost");
      $write("\n"); $fflush;
    end
  end
endmodule
