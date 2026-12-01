# Part 3 — MNIST MLP on a ZedBoard (Zynq-7020) with AIfES and a custom IP

*In progress.*

The MLP of part 2 is converted to C with AIfES (keras2aifes) and runs on the ARM Cortex-A9 of the Zynq. A floating-point multiplication IP is then added in the programmable logic (AXI4-Lite) and called from AIfES.
