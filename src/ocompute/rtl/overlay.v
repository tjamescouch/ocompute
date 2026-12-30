// ocompute overlay: a pre-flashed fabric that becomes any LUT4 netlist by
// loading SRAM, with no place and route.
//
// One LUT4 is evaluated per clock on LANES independent bits at once. Each
// configuration frame is a truth table, four source addresses and a
// destination: the routing is the addresses. Results are readable two frames
// after the one that made them; the host's scheduler keeps to that.
//
// Host protocol, bytes, integers little-endian. rx_ready is low while busy.
//   01 n16 frame*n       load configuration (10 bytes a frame)
//   02 a16 n16 word*n    write registers from address a (LANES/8 bytes a word)
//   03                   run; replies 52 cycles32
//   04 a16 n16           read registers; replies word*n
//   05                   identify; replies "OCv1" LANES AW
module oc_overlay #(
  parameter LANES = 64,
  parameter AW = 11
)(
  input clk,
  input rst,
  input [7:0] rx_data,
  input rx_valid,
  output rx_ready,
  output reg [7:0] tx_data,
  output reg tx_valid,
  input tx_ready
);
  localparam WB = LANES / 8;
  localparam S_CMD = 0, S_ARG = 1, S_PROG = 2, S_WRITE = 3, S_RUN = 4,
             S_DONE = 5, S_READ0 = 6, S_READ1 = 7, S_SEND = 8, S_ID = 9;

  reg [3:0] state;
  reg [7:0] cmd;
  reg [2:0] argn;
  reg [31:0] args;
  reg [AW:0] addr;
  reg [15:0] left;
  reg [7:0] bytes;
  reg [LANES-1:0] word;
  reg [79:0] frame_in;
  reg [31:0] cycles;

  // configuration SRAM
  reg [79:0] prog [0:(1<<AW)-1];
  reg [79:0] fr;
  reg [AW:0] pc;
  reg fetching, v1, v2, h2;
  reg [15:0] tt2;
  reg [AW-1:0] dst2;

  // register file: one write port, four read ports, so four copies
  reg [LANES-1:0] m0 [0:(1<<AW)-1];
  reg [LANES-1:0] m1 [0:(1<<AW)-1];
  reg [LANES-1:0] m2 [0:(1<<AW)-1];
  reg [LANES-1:0] m3 [0:(1<<AW)-1];
  reg [LANES-1:0] q0, q1, q2, q3;

  wire take = rx_valid && rx_ready;
  assign rx_ready = (state == S_CMD) || (state == S_ARG) || (state == S_PROG) || (state == S_WRITE);

  wire last_byte_w = (bytes == WB - 1);
  wire host_we = (state == S_WRITE) && take && last_byte_w;
  wire [LANES-1:0] host_word = {rx_data, word[LANES-1:8]};

  wire [LANES-1:0] f;
  genvar g;
  generate
    for (g = 0; g < LANES; g = g + 1) begin : lane
      assign f[g] = tt2[{q3[g], q2[g], q1[g], q0[g]}];
    end
  endgenerate

  wire we = host_we || v2;
  wire [AW-1:0] wa = host_we ? addr[AW-1:0] : dst2;
  wire [LANES-1:0] wd = host_we ? host_word : f;
  wire [AW-1:0] ra0 = (state == S_READ0) ? addr[AW-1:0] : fr[16 +: AW];

  always @(posedge clk) begin
    if (we) begin
      m0[wa] <= wd; m1[wa] <= wd; m2[wa] <= wd; m3[wa] <= wd;
    end
    q0 <= m0[ra0];
    q1 <= m1[fr[16 + AW +: AW]];
    q2 <= m2[fr[16 + 2*AW +: AW]];
    q3 <= m3[fr[16 + 3*AW +: AW]];
  end

  wire prog_we = (state == S_PROG) && take && (bytes == 9);
  always @(posedge clk) begin
    if (prog_we) prog[addr[AW-1:0]] <= {rx_data, frame_in[79:8]};
    fr <= prog[pc[AW-1:0]];
  end

  always @(posedge clk) begin
    if (rst) begin
      state <= S_CMD; tx_valid <= 0; fetching <= 0; v1 <= 0; v2 <= 0; h2 <= 0;
      pc <= 0; argn <= 0; bytes <= 0; cycles <= 0; addr <= 0; left <= 0;
      cmd <= 0; args <= 0; word <= 0; frame_in <= 0; tx_data <= 0; tt2 <= 0; dst2 <= 0;
    end else begin
      if (tx_valid && tx_ready) tx_valid <= 0;

      // the pipeline: fetch, read operands, look up and write
      v2 <= 0; h2 <= 0;
      if (fetching) begin pc <= pc + 1; v1 <= 1; end
      if (v1) begin
        tt2 <= fr[15:0];
        dst2 <= fr[60 +: AW];
        v2 <= fr[71];
        if (fr[72]) begin h2 <= 1; fetching <= 0; v1 <= 0; end
      end

      case (state)
        S_CMD: if (take) begin
          cmd <= rx_data; argn <= 0; bytes <= 0;
          if (rx_data == 8'h03) begin
            state <= S_RUN; pc <= 0; fetching <= 1; v1 <= 0; cycles <= 0;
          end else if (rx_data == 8'h05) state <= S_ID;
          else if (rx_data == 8'h01 || rx_data == 8'h02 || rx_data == 8'h04) state <= S_ARG;
        end
        S_ARG: if (take) begin
          args <= {rx_data, args[31:8]};
          argn <= argn + 1;
          if (cmd == 8'h01 && argn == 1) begin
            addr <= 0; left <= {rx_data, args[31:24]}; state <= S_PROG;
          end else if (argn == 3) begin
            addr <= args[8 +: AW+1]; left <= {rx_data, args[31:24]};
            state <= (cmd == 8'h02) ? S_WRITE : S_READ0;
          end
        end
        S_PROG: if (take) begin
          frame_in <= {rx_data, frame_in[79:8]};
          bytes <= bytes + 1;
          if (bytes == 9) begin
            bytes <= 0; addr <= addr + 1; left <= left - 1;
            if (left == 1) state <= S_CMD;
          end
        end
        S_WRITE: if (take) begin
          word <= host_word;
          bytes <= bytes + 1;
          if (last_byte_w) begin
            bytes <= 0; addr <= addr + 1; left <= left - 1;
            if (left == 1) state <= S_CMD;
          end
        end
        S_RUN: begin
          cycles <= cycles + 1;
          if (h2) begin state <= S_DONE; bytes <= 0; end
        end
        S_DONE: if (!tx_valid) begin
          tx_valid <= 1; bytes <= bytes + 1;
          tx_data <= (bytes == 0) ? 8'h52 : cycles[7:0];
          if (bytes != 0) cycles <= cycles >> 8;
          if (bytes == 4) state <= S_CMD;
        end
        S_READ0: state <= S_READ1;             // address presented
        S_READ1: begin word <= q0; bytes <= 0; state <= S_SEND; end
        S_SEND: if (!tx_valid) begin
          tx_valid <= 1; tx_data <= word[7:0]; word <= word >> 8;
          bytes <= bytes + 1;
          if (last_byte_w) begin
            addr <= addr + 1; left <= left - 1;
            state <= (left == 1) ? S_CMD : S_READ0;
          end
        end
        S_ID: if (!tx_valid) begin
          tx_valid <= 1; bytes <= bytes + 1;
          case (bytes)
            0: tx_data <= "O"; 1: tx_data <= "C"; 2: tx_data <= "v"; 3: tx_data <= "1";
            4: tx_data <= LANES; default: tx_data <= AW;
          endcase
          if (bytes == 5) state <= S_CMD;
        end
        default: state <= S_CMD;
      endcase
    end
  end
endmodule
