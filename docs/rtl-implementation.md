# Fixed-profile Wishbone MobileNet

The implementation is in `rtl/`: `wb_cnn.sv`, `cnn_core.sv`, `cnn_ram.sv`, and
`cnn_weights.sv`.
It implements the 30-operator integer graph using synchronous memories and a
16-lane × 8-pixel MAC array. `tools/compile_hardware.py` generates the profile include,
per-channel Q31 ROM (`qparams.mem`), bias ROM (`biases.mem`), pixel LUT,
diagnostic `weights.mem`, and hard-coded BRAM initialization parameters in
`cnn_weight_banks.vh` under `rtl/generated/`.

## Engine (`cnn_core.sv`)

One 128×128 image takes **116,974 clocks** in RTL simulation
(0.78 ms at 150 MHz; the previous 8-lane core took 1,678,363).

- **16 lanes × 8 pixels = 128 MACs.** Each MAC cycle computes 16 consecutive
  output channels of 8 output pixels (row-major `n0..n0+7`; MEAN and FC have
  one output pixel). The 8 pixel slots share one 128-bit weight word and each
  reads its own activations: one byte broadcast to its 16 lanes (CONV_2D, FC)
  or a 128-bit word holding the 16 channels (DEPTHWISE, MEAN). The compiler
  interleaves CONV_2D/FC weights in groups of 16 output channels (8 for the
  first CONV_2D, 4 for the FC). The MACs are DSP48E1 slices.
- **Banked activations.** Each activation buffer is 8 banks of 512 × 128 bits:
  pixel `n` of a tensor is in bank `n % 8`, row `(n / 8) * W + c / 16`
  (`W = max(1, channels / 16)` words per pixel). Output slot `s` always writes
  bank `s`. A crossbar routes each slot's read row to its bank; for every layer
  and kernel tap the 8 slots hit 8 different banks, except a stride-2
  DEPTHWISE (inputs at columns `2x + kx` fall on 4 banks), which runs each
  8-pixel group as two passes of 4 slots.
- **No QUANTIZE pass.** The first CONV_2D reads the raw image from 8
  word-interleaved dual-port banks: 16 consecutive words per clock hold all
  8 slots' bytes (6 bytes apart), and the pixel LUT is applied on the way into
  the MACs. The image RAM is never written while busy.
- **No gaps between groups.** Counters issue the next group's first MAC right
  after the previous group's last. Accumulators start from zero; the bias is
  added in the requantizer from a LUT ROM indexed like `qparams`. When a group
  finishes, each slot's 16 sums go into two shift registers feeding 16
  requantizers (two per slot) one lane per clock while the next group
  accumulates. The requantizers run in lockstep and share two qparam/bias
  lookups. Every group spans at least 8 clocks.
- **Pipelined for 150 MHz.** Four address stages (per-slot position, input
  pixel, bank and row, crossbar), both BRAM output registers, the slot/bank
  mux, a byte-select stage, and the 13-stage requantizer. Between layers the
  pipeline drains, since each layer reads the buffer the previous one wrote.

The weight ROM uses 54 RAMB36E1 primitives in two sets of 27: E holds the
even 64-bit words and O the odd ones, so any 8-byte aligned 128-bit read
takes one word from each. Read latency is 5 clocks, shared by the engine and
idle-time host readback. `qparams`, `biases` and the pixel LUT are LUT ROMs.

This release compiles both weights/biases and graph configuration into the bitstream.
`CONFIG_BYTES` reads zero; CFG_ADDR/CFG_DATA are unsupported. To retrain, rerun
the compiler and rebuild the bitstream with the corresponding constants.
Runtime weight loading, descriptor execution and descriptor validation are not implemented.
This keeps the memory schedule and buffer bounds fixed and reviewable.

## Reproduce image simulation

From this submodule, using Python 3.11 with the pinned runtime dependencies:

```powershell
.venv/Scripts/python tools/compile_hardware.py
$env:VIVADO_BIN='E:/AMDDesignTools/2026.1/Vivado/bin'
powershell -NoProfile -ExecutionPolicy Bypass -File sim/run.ps1
```

Default compilation includes the calibration image as fixture zero and four
held-out photos in `sim/images/animals128/`. Pass repeated `--image` arguments
to use other images already preprocessed to 128×128 RGB. The compiler uses
the native TensorFlow 2.20.0 interpreter without delegates. Alternatively,
`--cifar-test path/to/test_batch` selects the first held-out bird/cat/dog/horse
images from a trusted local CIFAR-10 Python distribution. Do not unpickle an
untrusted file. Generated fixtures, metadata and logs are under ignored `build/`.

The self-checking xsim testbench reads back all 54,898 initialized ROM words
through Wishbone, checks ROM write protection, writes raw RGB through the IMAGE window,
starts inference, checks every byte the engine stores (up to 16 per clock) at
its NHWC position in the golden stream and that each is stored exactly once
(layer 0 is folded into the first CONV_2D and never stored: 411,908 bytes per
image), and verifies final scores and sticky interrupts. It also checks masked writes, cancelled
requests, START without a complete image and busy protection. Mismatches stop at the first
image/layer/address with expected and actual bytes. Add each failing image to
the regression invocation before fixing RTL; regenerate goldens only from the
software oracle. Class agreement alone is not acceptance.

The runner first reads **every 64-bit word of the actual 54 RAMB36E1 banks**
through the 128-bit read port, alternating between the two ends of the ROM so
that every read changes bank and mux group, at even and odd word addresses,
and checks the 5-clock latency.
Long image inference then uses a cycle-equivalent ROM model selected
only by `CNN_FAST_SIM`. Pass `-PrimitiveInference` to run the complete image test
with the much slower Xilinx primitive models instead. Synthesis always uses the
banked primitives, not the simulation model. The weights occupy BRAM, not a
flip-flop register array, and are ready immediately after configuration/reset.

## Arithmetic

The tested Windows TensorFlow 2.20.0 native CPU kernels use a single rounded Q31
product for convolution/dense and double rounding for depthwise. The MEAN kernel
also uses double rounding. For this fixed 16-sample, equal-scale graph, the
sum of `q + 128` over the 4×4 window rounds as `(sum + 9) >> 4`, then subtracts 128.
These distinctions were verified against full intermediate traces. The signed
MAC path widens centered inputs to nine bits and accumulates into int32. The
compiler bounds partial sums using int64 and rejects positive requantizer shifts
or unsupported graph options. No floating-point arithmetic exists in RTL.

## Host contract

Use the MMIO offsets in `hardware-plan.md`, with the fixed-ROM exception above.
PARAM_DATA reads take about 9 clocks (the ROM's 5-clock latency). Host
readback returns the ROM as built, in the 16-lane layout.
Read ID `0x434e4e34`. MODEL_VALID is set immediately after reset because weights,
biases, requantization and the graph are built in. No program needs to load or
commit weights. MODEL_COMMIT (4) is retained as a harmless compatibility command.
PARAM_ADDR/PARAM_DATA support indirect ROM readback; PARAM_DATA writes are
rejected with error 7 and do not change MODEL_VALID or the ROM. Replacing weights
requires recompiling the profile and rebuilding/programming the bitstream.

For each image, write all 12,288 IMAGE words from offset `0x1000` through
`0xcffc` in ascending order, clear old causes
through IRQ_STATUS (W1C), then START (1). Image byte enables work,
but the completeness counters require ascending full-word loading; partial or
out-of-order image writes require restarting the complete image load.
The engine only reads the raw image, but START still requires a complete new
load (the completeness counter restarts at START).

The image can also come from hardware: `wb_cnn` has a stream input
(`i_px_we`, `i_px_word`, first byte in [7:0]). Each word goes to the next image
address, exactly like an ascending full-word host write, and counts toward the
same 49,152-byte completeness check. Words that arrive while busy or after a
full image are dropped. A stream word waits out a host access cycle on the same
RAM port. In the FPGA project, the ESP32 link's downscaler (`esp_downscale`)
drives it, so the MicroBlaze only issues ABORT before the image and START after
it. `sim/tb_wb_cnn.sv` loads every second frame this way and checks the tensors
and scores bit-exact against TFLite. Tie both inputs to 0 when they are unused.
Poll STATUS or enable DONE/ERROR IRQ bits. Read scores only after DONE; they are
signed int8 values sign-extended to 32 bits, not probabilities. ABORT (2) preserves
the built-in model but invalidates the image. Bus errors ACK and set sticky
ERROR without interrupting an active inference. Clear ERROR before restarting.

Error codes: 1 invalid access, 2 invalid command, 3 busy/protected, 4 reserved for
missing model, 5 stale causes or incomplete image, 6 parameter bounds, 7 ROM write.
Completion events take priority over W1C. Reset clears control state without
erasing BRAM. A direct Wishbone master must keep CYC asserted through ACK.
The wrapper captures address/data/controls on STB. The parent mux now retains
the selected request through ACK and asserts STALL to limit its pipelined
AXI/Wishbone bridge to one outstanding peripheral request.

## Synthesis and integration

`tools/synth.tcl` synthesizes the peripheral alone for XC7A100T-CSG324-1 and
records synthesis utilization and timing estimates under `build/synth/`.
The parent repository's `scripts/build_fpga.tcl` builds the integrated
system and exports routed timing, a bitstream and an XSA. The CNN uses
Wishbone region 5 and interrupt bit 6.
