# Part 2 — MNIST MLP on an STM32L4R9 with X-CUBE-AI

*In progress.*

Same board, firmware and UART protocol as [part 1](../1_CNN_STM32_XCubeAI), with a much bigger fully connected network: 784 → 512 → 256 → 128 → 64 → 10 (575,050 parameters, 2.19 MiB in float32), which does not fit in the 2 MB of flash without the X-CUBE-AI compression.
