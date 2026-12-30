// The ocompute overlay on a Muse Lab iCESugar-Pro (ECP5 LFE5U-25F), behind the
// iCELink serial port at 115200 8N1. src/ocompute/rtl/overlay.v has the protocol.
//
// LEDs (active low): green = idle, blue = replying, red = a byte arrived while
// the overlay was busy and was lost; it stays lit until reset.
module top(
  input clk25,
  input btn_n,
  input uart_rx_i,
  output uart_tx_o,
  output led_r_n,
  output led_g_n,
  output led_b_n
);
  parameter DIV = 217;   // 25 MHz / 115200

  // Reset for 15 clocks after configuration, then whenever the button is down.
  reg [3:0] por;
  reg btn_meta, btn_s;
  initial por = 0;
  always @(posedge clk25) begin
    btn_meta <= btn_n; btn_s <= btn_meta;
    if (por != 15) por <= por + 1;
  end
  wire rst = (por != 15) | ~btn_s;

  wire [7:0] rxd, txd;
  wire rxv, rx_ready, txv, busy;
  uart_rx #(.DIV(DIV)) rx0(.clk(clk25), .rst(rst), .rx(uart_rx_i), .data(rxd), .valid(rxv));
  uart_tx #(.DIV(DIV)) tx0(.clk(clk25), .rst(rst), .data(txd), .send(txv), .tx(uart_tx_o), .busy(busy));
  oc_overlay core(.clk(clk25), .rst(rst), .rx_data(rxd), .rx_valid(rxv), .rx_ready(rx_ready),
    .tx_data(txd), .tx_valid(txv), .tx_ready(~busy));

  reg lost;
  always @(posedge clk25) if (rst) lost <= 0; else if (rxv && !rx_ready) lost <= 1;
  assign led_r_n = ~lost;
  assign led_g_n = busy;
  assign led_b_n = ~busy;
endmodule
