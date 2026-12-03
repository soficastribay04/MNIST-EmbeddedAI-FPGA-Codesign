# MNIST on embedded targets: STM32 (X-CUBE-AI) and Zynq (AIfES + custom IP)

**Sofia Castrillon Bayona** — MINES Saint-Étienne (ISMIN), Semester 9
Courses: **Embedded AI** and **FPGA & HW/SW Co-design**

Handwritten digit recognition (MNIST) trained in Python/Keras, converted to C and executed on two embedded targets:

- an **STM32L4R9I-DISCO** microcontroller (Cortex-M4, 2 MB flash), with ST's **X-CUBE-AI**;
- a **ZedBoard (Zynq-7020)**: the network runs on the ARM Cortex-A9 with the open-source **AIfES** library (Fraunhofer IMS), and part of the computation is moved to a **custom IP in the programmable logic**, connected through AXI4-Lite.

In every case the PC sends a 28×28 image over UART, the board runs the inference and sends back the result, and a Python script compares it with the expected label.

```
PC (Python) --- 784 pixels (UART) --->  board (inference)  --- result (UART) ---> PC
```

## Parts

| Part | Target | Tool | Model | Course | Status |
|---|---|---|---|---|---|
| [1. CNN on STM32](1_CNN_STM32_XCubeAI) | STM32L4R9 | X-CUBE-AI | CNN, 6,478 parameters | Embedded AI | ✅ 99/100 on the board |
| [2. MLP on STM32](2_MLP_STM32_XCubeAI) | STM32L4R9 | X-CUBE-AI (compression low) | MLP 784-512-256-128-64-10, 575,050 parameters | Embedded AI | ✅ 100/100 on the board |
| [3. MLP on Zynq](3_MLP_Zynq_AIfES) | ZedBoard (ARM + PL) | AIfES, Vivado, Vitis | same MLP | Embedded AI + FPGA & Co-design | ✅ 100/100 on the board, with and without the IP |

Part 3 is done in three steps:

1. **Software only:** AIfES F32 inference on the ARM Cortex-A9 (Vivado block design with the processing system, Vitis standalone application).
2. **Hardware IP:** a floating-point multiplication IP created with *Create and Package New IP* (AXI4-Lite slave), added to the block design, new bitstream.
3. **HW/SW co-design:** the AIfES dense layers call the IP from the ARM (`Xil_Out32` / `Xil_In32`), in 4 modes; results and inference time compared with the software-only version, and memory analysis (weights, activations, what fits in the PL).

## Results summary

| | Part 1 — CNN, STM32 | Part 2 — MLP, STM32 | Part 3 — MLP, Zynq ARM | Part 3 — MLP, Zynq ARM + IP |
|---|---|---|---|---|
| Parameters | 6,478 | 575,050 | 575,050 | 575,050 |
| Test accuracy in Python | — | 97.84 % (balanced test set) | 97.84 % | 97.84 % |
| MACC / inference | 23,874 | 576,160 | 576,160 | 576,160 |
| Weights memory | 25.3 KiB | 593 KiB (compressed, 2.19 MiB in float32) | 2.19 MiB (F32) | 2.19 MiB (F32) |
| RAM for inference | 5.86 KiB | 7.97 KiB | 6,272 B (AIfES buffers) | 6,272 B |
| Accuracy on the board (100 images) | 99/100 | 100/100 | 100/100 | 100/100 (same scores as the ARM) |
| Inference time | — | — | 17.6 ms | 52.0 ms (best of 4 modes; AXI bus cost ≈ 60 ns per access) |
| Hardware used in the PL | — | — | — | 198 LUT, 205 FF, 2 DSP48, timing met at 100 MHz |

## Tools

| | Version |
|---|---|
| Python / Keras | Google Colab (TensorFlow 2.x) |
| STM32CubeMX / STM32CubeIDE | CubeMX 6.15.0, X-CUBE-AI 10.1.0 (ST Edge AI Core 2.1.0) |
| AIfES | [AIfES_for_Arduino](https://github.com/Fraunhofer-IMS/AIfES_for_Arduino) + AIfES-Converter (keras2aifes) |
| Vivado / Vitis | 2024.2 |
| Boards | STM32L4R9I-DISCO, Avnet ZedBoard (Zynq-7020) |

## Repository structure

```
1_CNN_STM32_XCubeAI/   Part 1: small CNN on STM32 with X-CUBE-AI
2_MLP_STM32_XCubeAI/   Part 2: MLP on STM32 with X-CUBE-AI compression
3_MLP_Zynq_AIfES/      Part 3: MLP on the ZedBoard with AIfES, custom IP in the PL
```

Each folder has its own README with the details: model, conversion, embedded code, test procedure and results.

The course provided the CNN training script, the UART test script, the C code of the X-CUBE-AI application template, the MLP training notebook and the AIfES converter. They were adapted for this project.
