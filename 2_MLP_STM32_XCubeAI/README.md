# Part 2 — MNIST MLP on an STM32L4R9 with X-CUBE-AI (weight compression)

Second part of the Embedded AI course (MINES Saint-Étienne). Same board, firmware and UART protocol as [part 1](../1_CNN_STM32_XCubeAI), but with a much bigger fully connected network trained in my own Colab notebook. In float32 its weights do not fit in the 2 MB of flash of the STM32L4R9, so the X-CUBE-AI weight compression is needed. The same model is used in [part 3](../3_MLP_Zynq_AIfES) on the Zynq.

```
PC (Python)  --- 784 float32 (3136 bytes, x/255 - 0.5) --->  STM32L4R9 (X-CUBE-AI inference)
             <--- 10 scores (uint8, x255) -----------------
```

## Model and training

Notebook: `notebook/emnist_mlp_training_aifes.ipynb` (Google Colab, TensorFlow 2.x / Keras 3, with all outputs).

- MNIST loaded with `tf.keras.datasets.mnist`, pixels normalized as **`x / 255 - 0.5`** (range [-0.5, 0.5]) and flattened to 784 values
- Dataset balanced so every digit has the same number of images: 54,210 training images, 8,920 test images
- Adam (learning rate 1e-3), batch size 128, 20 epochs, sparse categorical cross-entropy

| Layer | Output | Parameters |
|---|---|---|
| Dense 512, ReLU | 512 | 401,920 |
| Dense 256, ReLU | 256 | 131,328 |
| Dense 128, ReLU | 128 | 32,896 |
| Dense 64, ReLU | 64 | 8,256 |
| Dense 10, softmax | 10 | 650 |
| **Total** | | **575,050 (2.19 MiB in float32)** |

**Accuracy: 97.84 % on the balanced test set** (99.27 % on the training set). The test set is also used as validation data during training, as in the course notebook.

![Training curves](results/training_curves.png)

The model is exported as `.h5`, `.tflite` and the training history (`model/`).

## Conversion with X-CUBE-AI

STM32CubeMX 6.15 with X-CUBE-AI 10.1.0 (ST Edge AI Core 2.1.0), *Application Template*, network name `mnist`, target `stm32l4`, optimization **balanced**.

The `.h5` saved by the recent Keras 3 of Colab could not be imported (`Unrecognized keyword arguments passed to Dense: {'quantization_config': None}`: this field is unknown to the Keras version embedded in X-CUBE-AI). The **`.tflite`** export of the same model (same weights) was used instead.

<p align="center"><img src="results/model_graph.png" alt="Model graph" height="550"></p>

### Without compression: the model does not fit

![Analyze without compression](results/analyze_panel_none.png)

With compression *none*, the weights take 2,300,200 B (2.19 MiB) and the whole firmware **2.20 MiB > 2.00 MiB of internal flash**: CubeMX reports *"Required Ram or Flash size for mnist is bigger than available Ram or Flash"*.

### With compression *low*: it fits

![Analyze with low compression](results/analyze_panel_low.png)

| | Compression none | Compression low |
|---|---|---|
| Complexity | 576,160 MACC | 576,160 MACC |
| Weights | 2,300,200 B (2.19 MiB) | **607,528 B (593.29 KiB), −73.6 %** |
| Total flash (weights + runtime) | 2.20 MiB ❌ | **604.25 KiB** ✅ |
| Activations (RAM) | 5.06 KiB | 5.06 KiB |
| Total RAM | 7.97 KiB | 7.97 KiB |

The compression only changes how the weights are stored, not the computation (same MACC, activations still in float32). In the generated C graph (`results/mnist_analyze_report_low.txt`):

- the weights of the **three biggest layers** (`gemm_0`, `gemm_1`, `gemm_2`, 565,248 weights) become `lut8_float`: each weight is an **8-bit index into a table of 256 float values** (weight sharing / clustering), so 1 byte instead of 4. The multiplications are of type `smul_f32_f8` (98.3 % of them);
- the **two last layers** (`gemm_3`, `gemm_4`) are small and stay in float32 (`smul_f32_f32`).

The memory layout shows that the activation buffer is reused from layer to layer; the peak (5.06 KiB) is in the first layer, where the 784-float input and the 512-float output coexist.

![Memory layout](results/memory_layout.png)

Full reports: `results/mnist_analyze_report_none.txt` and `results/mnist_analyze_report_low.txt`.

## Firmware

The STM32CubeIDE project is a copy of the part 1 project where only the network was changed in the `.ioc` (`firmware/Embedded_IA_2_MLP.ioc`). `firmware/main.c` and `firmware/app_x-cube-ai.c` are identical to part 1: the input (784 float32) and output (10 values) sizes are the same, only the generated network files change.

## Test on the board

`host/Test_Comunication_MLP.py` is the part 1 script with one change: the MNIST test set (`[0, 1]`, from part 1) is shifted by **−0.5** before being sent, to match the normalization used during training. The 28×28 image is sent as 784 consecutive float32 values (row-major), which is exactly the flattened input of the MLP, so no reshape is needed. The test set is read from `../../1_CNN_STM32_XCubeAI/model/`.

```bash
pip install pyserial numpy
python3 2_MLP_STM32_XCubeAI/host/Test_Comunication_MLP.py | tee 2_MLP_STM32_XCubeAI/results/log_parte2_mlp.txt
```

**Result: 100 / 100 images correctly classified on the board, with the compressed weights.**

![Board results](results/board_results_mlp.png)

- The least confident answer is image 39, a 2 (0.83 for 2, 0.16 for 3). All other images have a score ≥ 0.97.
- Some scores are exactly 1.0 (instead of 0.996): when the softmax output is exactly 1.0 in float32, 1.0 × 255 = 255 fits in the `uint8`.
- Image 19, the 3 that the CNN of part 1 read as an 8, is correctly classified (score 0.996).

## CNN (part 1) vs MLP (part 2), same 100 test images

| | CNN — part 1 | MLP — part 2 |
|---|---|---|
| Parameters | 6,478 | 575,050 (×89) |
| MACC / inference | 23,874 | 576,160 (×24) |
| Weights in flash | 25.30 KiB | 593.29 KiB with compression (2.19 MiB without) |
| Total RAM | 5.86 KiB | 7.97 KiB |
| Accuracy on the board (100 images) | 99/100 | 100/100 |
| Mean score of the predicted class | 0.972 | 0.995 |

The MLP is a bit more accurate and more confident, but it needs about 23 times more flash (even after compression) and 24 times more computation. On a microcontroller the CNN is the more efficient choice: convolutions reuse the same few weights all over the image, while every input pixel of the MLP has its own weight for every neuron of the first layer (401,408 weights in that layer alone).

## Content

```
notebook/   emnist_mlp_training_aifes.ipynb (training, export, AIfES conversion for part 3)
model/      5dense-mnist-10class-finetuned .h5 / .tflite / -history.json
firmware/   main.c, app_x-cube-ai.c, Embedded_IA_2_MLP.ioc
host/       Test_Comunication_MLP.py (UART test), plot_board_results.py (figure)
results/    analyze reports (none / low), CubeMX screenshots, training curves, board log and figure
```

The training notebook, the UART test script and the C code of the user sections were provided in the course and adapted for this project.
