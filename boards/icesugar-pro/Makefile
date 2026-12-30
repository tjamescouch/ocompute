# The overlay for the iCESugar-Pro.
#   make sim    the whole board design, driven bit by bit over its serial pin
#   make bit    yosys -> nextpnr-ecp5 -> ecppack (OSS CAD Suite, or the yowasp wheels)
#   make prog   copy the bitstream onto the iCELink USB volume
SRCS = uart.v top.v ../../src/ocompute/rtl/overlay.v

pick    = $(shell command -v $(1) || echo yowasp-$(1))
YOSYS   = $(call pick,yosys)
NEXTPNR = $(call pick,nextpnr-ecp5)
ECPPACK = $(call pick,ecppack)

sim:
	python3 -m pytest -q ../../tests/test_fpga.py -k board

overlay.json: $(SRCS)
	$(YOSYS) -q -p "read_verilog $(SRCS); synth_ecp5 -top top -json $@"

overlay.config: overlay.json icesugar-pro.lpf
	$(NEXTPNR) --25k --package CABGA256 --speed 6 --json $< --textcfg $@ --lpf icesugar-pro.lpf --freq 25 || { rm -f $@; exit 1; }

overlay.bit: overlay.config
	$(ECPPACK) $< $@

bit: overlay.bit

prog: overlay.bit
	cp overlay.bit /Volumes/iCELink/

clean:
	rm -f overlay.json overlay.config overlay.bit

.PHONY: sim bit prog clean
