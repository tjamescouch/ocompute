# The overlay on an iCESugar-Pro

`top.v` puts [`overlay.v`](../../src/ocompute/rtl/overlay.v) behind the serial port of a Muse Lab
iCESugar-Pro (ECP5 LFE5U-25F), at 115200 baud.

**It has not run on a board yet.** What has been checked: the whole design in Icarus Verilog, driven bit by
bit through its serial pins (`make sim`), and synthesis by yosys: 2,191 LUT4, 692 flip-flops and 41 of 56
block RAMs. Place and route, and so the clock speed, has not been run here.

```sh
make sim    # needs iverilog and pytest
make bit    # needs yosys, nextpnr-ecp5 and ecppack (OSS CAD Suite or the yowasp wheels)
make prog   # copies the bitstream to the board's USB volume
```

Then `f.on("fpga-board")(x)` uses the first serial board it finds. To name the port, register one:
`oc.runtime().register(FpgaBackend("serial:/dev/cu.usbmodem101"))`, from `ocompute.backends.fpga`.

A configuration frame is 10 bytes, so 425 frames take about 0.4 s to send at this baud rate. The fabric
then runs them in 34 us at 25 MHz. A faster link is the first thing to add.

`uart.v` and `icesugar-pro.lpf` come from [sel2rtl](https://github.com/tjamescouch/sel2rtl) (MIT).
